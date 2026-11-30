// Replace once-allocations of a constant size with static objects.
//
// A Host's malloc is Picolibc's nano-malloc over one static arena in the raw
// heap, so a block of it is a range of the arena: its accesses are raw-heap
// accesses, and the arena, which nano-malloc reads and writes as headers and
// free lists, never moves to a typed heap. An allocation that runs at most
// once needs no allocator, though: it can be a static object of its size,
// which the typed-heap placement then places like any other object
// (docs/architecture/host-typed-heaps.md, stage 6).
//
// The once-rule is narrow on purpose, since every Udon export may run any
// number of times:
//
// - The static constructor that is not an export runs exactly once, at build
//   time (vrc-evaluate-host-constructors), before any export. A block of it
//   that no cycle contains runs at most once, and so does every block that
//   no cycle contains of a private function whose one reference is a call in
//   such a block.
// - A call guarded by a null test of an internal pointer global that starts
//   null and that only the guarded store of the call's result writes, with
//   nothing that may have an effect between the test and the store, runs at
//   most once: the static object's address is not null, and nothing resets
//   the global. `if (!p) p = malloc(n);`
//
// The replaced call's result is the static address; calloc's zeros, and the
// zeros of a fresh arena block, are the object's zero initial value. A free
// of the static object is erased: nothing is ever freed. A realloc of it, or
// a free that may also free a block of nano-malloc, keeps the call. Every
// candidate must also meet the eligibility rule of the typed heaps on the
// program with the replacements, checked with the points-to analysis on a
// copy of the module; otherwise the allocation keeps nano-malloc.
//
// LLVM's GlobalOpt already makes a static `.body` of a constant-size
// allocation smaller than 2048 bytes that is stored to one global and only
// dereferenced through it (vrc-normalize-host-global-address-spaces moves it
// to address space 0); this pass covers the calls that reach the Host as
// calls.
#include "VRC/Analysis/HostPointsTo.h"
#include "VRC/Conversion/HostObjectEligibility.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_REPLACEONCEHOSTALLOCATIONSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
namespace host = ::vrc::udonhl;

constexpr StringLiteral mallocKind = "malloc";
constexpr StringLiteral callocKind = "calloc";
/// The allocator itself: its calls of malloc are not the program's.
constexpr StringLiteral allocatorFunctions[] = {"malloc", "calloc", "realloc",
                                                "free"};
/// The largest static object a once-allocation becomes.
constexpr uint64_t maximumBytes = uint64_t{1} << 24;

/// `if (!global) global = <call>;`: the global, its one store, and every
/// load of it.
struct Guard {
  host::GlobalOp global;
  host::StoreOp store;
  SmallVector<host::LoadOp> loads;
};

/// One malloc or calloc call of the program.
struct Site {
  func::CallOp call;
  /// `<function>:<kind><n>`.
  std::string name;
  std::string function;
  StringRef kind;
  std::optional<uint64_t> bytes;
  /// Why it keeps nano-malloc; empty while it may be replaced.
  std::string reason;
  /// How it runs at most once.
  StringRef once;
  std::optional<Guard> guard;
  /// The static object that replaced it.
  std::string object;
};

bool isNullInteger(Value value) {
  if (matchPattern(value, m_Zero()))
    return true;
  auto toInteger = value.getDefiningOp<host::PtrToIntOp>();
  auto toPointer =
      toInteger ? toInteger->getOperand(0).getDefiningOp<host::IntToPtrOp>()
                : host::IntToPtrOp();
  return toPointer && matchPattern(toPointer.getAddress(), m_Zero());
}

/// Every malloc and calloc call outside the allocator, in walk order.
SmallVector<Site, 0> collectSites(ModuleOp module) {
  SmallVector<Site, 0> sites;
  for (func::FuncOp function : module.getOps<func::FuncOp>()) {
    if (function.isExternal() ||
        llvm::is_contained(allocatorFunctions, function.getSymName()))
      continue;
    llvm::StringMap<unsigned> counts;
    function.walk([&](func::CallOp call) {
      StringRef callee = call.getCallee();
      StringRef kind = callee == mallocKind   ? StringRef(mallocKind)
                       : callee == callocKind ? StringRef(callocKind)
                                              : StringRef();
      if (kind.empty() || call.getNumResults() != 1 ||
          !isa<host::PtrType>(call.getResult(0).getType()) ||
          call.getNumOperands() != (kind == mallocKind ? 1u : 2u))
        return;
      Site site;
      site.call = call;
      site.kind = kind;
      site.function = function.getSymName().str();
      site.name =
          site.function + ":" + kind.str() + std::to_string(counts[kind]++);
      uint64_t bytes = 1;
      bool constant = true, overflow = false;
      for (Value operand : call.getOperands()) {
        APInt value;
        if (!matchPattern(operand, m_ConstantInt(&value))) {
          constant = false;
          continue;
        }
        if (value.getActiveBits() > 32 ||
            bytes * value.getZExtValue() > maximumBytes)
          overflow = true;
        else
          bytes *= value.getZExtValue();
      }
      if (!constant)
        site.reason = "malloc_dynamic_size";
      else if (overflow || bytes == 0)
        site.reason = "malloc_size_out_of_range";
      else
        site.bytes = bytes;
      sites.push_back(std::move(site));
    });
  }
  return sites;
}

/// The functions that run at most once, and the blocks of them that no
/// cycle contains.
class OnceAnalysis {
public:
  explicit OnceAnalysis(ModuleOp module) {
    std::optional<SymbolTable::UseRange> uses =
        SymbolTable::getSymbolUses(&module.getBodyRegion());
    // Without every reference, no function is known to run once.
    if (!uses)
      return;
    llvm::StringMap<SmallVector<Operation *>> users;
    for (const SymbolTable::SymbolUse &use : *uses)
      users[use.getSymbolRef().getRootReference()].push_back(use.getUser());
    for (func::FuncOp function : module.getOps<func::FuncOp>())
      if (function->hasAttr("vrc.internal_static_constructor") &&
          !function.isExternal() && !users.count(function.getSymName()))
        once.insert(function);
    bool changed;
    do {
      changed = false;
      for (func::FuncOp function : module.getOps<func::FuncOp>()) {
        if (once.contains(function) || function.isExternal() ||
            !function.isPrivate())
          continue;
        auto found = users.find(function.getSymName());
        if (found == users.end() || found->second.size() != 1)
          continue;
        auto call = dyn_cast<func::CallOp>(found->second.front());
        if (call && runsOnce(call)) {
          once.insert(function);
          changed = true;
        }
      }
    } while (changed);
  }

  /// Whether `operation` runs at most once in the whole program.
  bool runsOnce(Operation *operation) {
    auto function = dyn_cast<func::FuncOp>(operation->getParentOp());
    return function && once.contains(function) &&
           !inCycle(operation->getBlock());
  }

private:
  bool inCycle(Block *block) {
    if (auto found = cyclic.find(block); found != cyclic.end())
      return found->second;
    SmallVector<Block *> work(block->getSuccessors().begin(),
                              block->getSuccessors().end());
    llvm::SmallPtrSet<Block *, 16> seen;
    bool result = false;
    while (!work.empty()) {
      Block *next = work.pop_back_val();
      if (next == block) {
        result = true;
        break;
      }
      if (!seen.insert(next).second)
        continue;
      work.append(next->getSuccessors().begin(), next->getSuccessors().end());
    }
    cyclic[block] = result;
    return result;
  }

  llvm::DenseSet<Operation *> once;
  llvm::DenseMap<Block *, bool> cyclic;
};

/// Whether every use of `value`, a loaded guard pointer, dereferences it or
/// compares it with null.
bool onlyDereferenced(Value value) {
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    unsigned index = use.getOperandNumber();
    if (isa<host::LoadOp>(user) || (isa<host::StoreOp>(user) && index == 1) ||
        (isa<host::MemsetOp>(user) && index == 0) ||
        (isa<host::MemcpyOp, host::MemmoveOp>(user) && index < 2) ||
        (isa<host::PtrAddOp>(user) && index == 0))
      continue;
    if (auto call = dyn_cast<func::CallOp>(user);
        call && call.getCallee() == "free")
      continue;
    if (auto toInteger = dyn_cast<host::PtrToIntOp>(user);
        toInteger &&
        llvm::all_of(toInteger->getUsers(), [&](Operation *compare) {
          auto integerCompare = dyn_cast<arith::CmpIOp>(compare);
          return integerCompare &&
                 (integerCompare.getPredicate() == arith::CmpIPredicate::eq ||
                  integerCompare.getPredicate() == arith::CmpIPredicate::ne) &&
                 llvm::any_of(compare->getOperands(), isNullInteger);
        }))
      continue;
    return false;
  }
  return true;
}

/// Whether `global` starts null and is a pointer global no other global's
/// initializer names.
bool isNullPointerGlobal(ModuleOp module, host::GlobalOp global) {
  auto pointer = dyn_cast<host::PtrType>(global.getStorageType());
  if (!pointer || pointer.getAddressSpace() != 0 ||
      global.getLinkage() != "internal" || global.getAddressSpace() != 0 ||
      global.getConstant() || global.getRelocations() ||
      global->hasAttr("vrc.udon_variable"))
    return false;
  Attribute initial = global.getInitialValueAttr();
  if (initial && !isa<UnitAttr>(initial)) {
    if (auto integer = dyn_cast<IntegerAttr>(initial)) {
      if (!integer.getValue().isZero())
        return false;
    } else if (auto bytes = dyn_cast<DenseI8ArrayAttr>(initial)) {
      if (llvm::any_of(bytes.asArrayRef(), [](int8_t byte) { return byte; }))
        return false;
    } else {
      return false;
    }
  }
  for (host::GlobalOp other : module.getOps<host::GlobalOp>())
    if (auto relocations = other.getRelocations())
      for (Attribute attribute : *relocations)
        if (auto relocation = host::GlobalRelocation::parse(attribute);
            relocation && relocation->symbol &&
            relocation->symbol.getValue() == global.getSymName())
          return false;
  return true;
}

/// The null guard of `site`, or none. `reason` is set when the guard is
/// sound but a loaded guard pointer is used other than by a dereference or
/// a comparison with null.
std::optional<Guard> findGuard(ModuleOp module, Site &site,
                               std::string &reason) {
  Operation *call = site.call;
  Block *block = call->getBlock();
  Block *test = block->getSinglePredecessor();
  auto branch =
      test ? dyn_cast<cf::CondBranchOp>(test->getTerminator()) : nullptr;
  if (!branch || branch.getTrueDest() == branch.getFalseDest())
    return std::nullopt;
  auto compare = branch.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!compare || (compare.getPredicate() != arith::CmpIPredicate::eq &&
                   compare.getPredicate() != arith::CmpIPredicate::ne))
    return std::nullopt;
  Value tested = isNullInteger(compare.getRhs())   ? compare.getLhs()
                 : isNullInteger(compare.getLhs()) ? compare.getRhs()
                                                   : Value();
  auto toInteger =
      tested ? tested.getDefiningOp<host::PtrToIntOp>() : host::PtrToIntOp();
  auto load = toInteger ? toInteger->getOperand(0).getDefiningOp<host::LoadOp>()
                        : host::LoadOp();
  if (!load || load->getBlock() != test)
    return std::nullopt;
  Block *whenNull = compare.getPredicate() == arith::CmpIPredicate::eq
                        ? branch.getTrueDest()
                        : branch.getFalseDest();
  if (whenNull != block)
    return std::nullopt;
  // Nothing between the test and the store may run the call again or reset
  // the global, a suspension included.
  for (Operation *operation = load->getNextNode(); operation != branch;
       operation = operation->getNextNode())
    if (!isMemoryEffectFree(operation))
      return std::nullopt;
  for (Operation &operation : *block) {
    if (&operation == call)
      break;
    if (!isMemoryEffectFree(&operation))
      return std::nullopt;
  }
  host::StoreOp store;
  for (Operation *operation = call->getNextNode(); operation;
       operation = operation->getNextNode()) {
    if ((store = dyn_cast<host::StoreOp>(operation)))
      break;
    if (!isMemoryEffectFree(operation))
      return std::nullopt;
  }
  if (!store || store.getValue() != site.call.getResult(0))
    return std::nullopt;
  auto loaded = load.getPointer().getDefiningOp<host::AddressOfOp>();
  auto stored = store.getPointer().getDefiningOp<host::AddressOfOp>();
  if (!loaded || !stored || loaded.getGlobal() != stored.getGlobal())
    return std::nullopt;
  auto global = module.lookupSymbol<host::GlobalOp>(loaded.getGlobal());
  if (!global || !isNullPointerGlobal(module, global))
    return std::nullopt;
  // The guarded store is the only one: every address of the global is the
  // pointer of a load or of that store.
  Guard guard{global, store, {}};
  std::optional<SymbolTable::UseRange> uses =
      SymbolTable::getSymbolUses(global, &module.getBodyRegion());
  if (!uses)
    return std::nullopt;
  for (const SymbolTable::SymbolUse &use : *uses) {
    auto address = dyn_cast<host::AddressOfOp>(use.getUser());
    if (!address)
      return std::nullopt;
    for (OpOperand &addressUse : address.getResult().getUses()) {
      Operation *user = addressUse.getOwner();
      if (auto read = dyn_cast<host::LoadOp>(user);
          read && isa<host::PtrType>(read.getResult().getType())) {
        guard.loads.push_back(read);
        continue;
      }
      if (user == store.getOperation() && addressUse.getOperandNumber() == 1)
        continue;
      return std::nullopt;
    }
  }
  for (host::LoadOp read : guard.loads)
    if (!onlyDereferenced(read.getResult())) {
      reason = "malloc_guard_pointer_use";
      return std::nullopt;
    }
  return guard;
}

/// Decides how each site runs at most once, or why it may not.
void decideOnce(ModuleOp module, MutableArrayRef<Site> sites) {
  if (llvm::all_of(sites,
                   [](const Site &site) { return !site.reason.empty(); }))
    return;
  OnceAnalysis analysis(module);
  for (Site &site : sites) {
    if (!site.reason.empty())
      continue;
    if (analysis.runsOnce(site.call)) {
      site.once = "static_constructor";
      continue;
    }
    std::string reason;
    if (std::optional<Guard> guard = findGuard(module, site, reason)) {
      site.once = "null_guard";
      site.guard = std::move(guard);
      continue;
    }
    site.reason = reason.empty() ? "malloc_not_once" : reason;
  }
}

/// Replaces the calls of `chosen` with static objects.
void replace(ModuleOp module, MutableArrayRef<Site> sites,
             const std::set<unsigned> &chosen) {
  MLIRContext *context = module.getContext();
  OpBuilder builder(context);
  SymbolTable symbols(module);
  Type pointer = host::PtrType::get(context, 0);
  for (unsigned index : chosen) {
    Site &site = sites[index];
    Location location = site.call.getLoc();
    uint64_t bytes = *site.bytes;
    std::string name = site.name;
    std::replace(name.begin(), name.end(), ':', '.');
    builder.setInsertionPointToStart(module.getBody());
    auto global = host::GlobalOp::create(
        builder, location, name,
        LLVM::LLVMArrayType::get(builder.getI8Type(), bytes),
        DenseI8ArrayAttr::get(context, SmallVector<int8_t>(bytes, 0)),
        "internal", 0, 8, /*constant=*/false);
    global->setAttr("vrc.host_allocation", builder.getStringAttr(site.name));
    // A unique symbol, renamed if a C global already has the name.
    global->remove();
    symbols.insert(global, module.getBody()->begin());
    site.object = global.getSymName().str();
    auto addressOf = [&](Operation *before) {
      builder.setInsertionPoint(before);
      return host::AddressOfOp::create(builder, location, pointer,
                                       global.getSymName());
    };
    host::AddressOfOp address = addressOf(site.call);
    site.call.getResult(0).replaceAllUsesWith(address.getResult());
    site.call.erase();
    if (site.guard) {
      // The guard holds a flag: 1 once the object is allocated.
      builder.setInsertionPoint(site.guard->store);
      Value one = arith::ConstantOp::create(builder, location,
                                            builder.getI32IntegerAttr(1));
      Value flag = host::IntToPtrOp::create(builder, location, pointer, one);
      site.guard->store.getValueMutable().assign(flag);
      for (host::LoadOp load : site.guard->loads)
        for (OpOperand &use :
             llvm::make_early_inc_range(load.getResult().getUses()))
          if (!isa<host::PtrToIntOp>(use.getOwner()))
            use.set(addressOf(use.getOwner()).getResult());
    }
    if (address.getResult().use_empty())
      address.erase();
  }
}

/// Every call of `callee`, in walk order.
SmallVector<func::CallOp> callsOf(ModuleOp module, StringRef callee) {
  SmallVector<func::CallOp> calls;
  module.walk([&](func::CallOp call) {
    if (call.getCallee() == callee && call.getNumOperands() >= 1)
      calls.push_back(call);
  });
  return calls;
}

struct ReplaceOnceHostAllocationsPass
    : impl::ReplaceOnceHostAllocationsPassBase<ReplaceOnceHostAllocationsPass> {
  Statistic numReplaced{this, "replaced",
                        "Once-allocations replaced with static objects"};

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<Site, 0> sites = collectSites(module);
    if (sites.empty())
      return;
    decideOnce(module, sites);
    std::set<unsigned> chosen;
    for (auto [index, site] : llvm::enumerate(sites))
      if (site.reason.empty())
        chosen.insert(index);
    // The frees of the chosen objects, by walk order.
    SmallVector<unsigned> erasedFrees;
    while (!chosen.empty()) {
      std::map<unsigned, std::string> rejected;
      if (succeeded(check(module, chosen, rejected, erasedFrees)))
        break;
      for (auto &[index, reason] : rejected) {
        sites[index].reason = std::move(reason);
        chosen.erase(index);
      }
    }
    if (!chosen.empty()) {
      replace(module, sites, chosen);
      SmallVector<func::CallOp> frees = callsOf(module, "free");
      for (unsigned index : erasedFrees) {
        Operation *address = frees[index].getOperand(0).getDefiningOp();
        frees[index].erase();
        if (isa_and_nonnull<host::AddressOfOp>(address) && address->use_empty())
          address->erase();
      }
    }
    numReplaced += chosen.size();

    Builder builder(&getContext());
    SmallVector<Attribute> entries;
    for (const Site &site : sites) {
      SmallVector<NamedAttribute> fields{
          builder.getNamedAttr("site", builder.getStringAttr(site.name)),
          builder.getNamedAttr("function",
                               builder.getStringAttr(site.function)),
          builder.getNamedAttr("kind", builder.getStringAttr(site.kind))};
      if (site.bytes)
        fields.push_back(builder.getNamedAttr(
            "bytes", builder.getI64IntegerAttr(*site.bytes)));
      if (site.reason.empty()) {
        fields.push_back(
            builder.getNamedAttr("object", builder.getStringAttr(site.object)));
        fields.push_back(
            builder.getNamedAttr("once", builder.getStringAttr(site.once)));
      } else {
        fields.push_back(
            builder.getNamedAttr("reason", builder.getStringAttr(site.reason)));
      }
      entries.push_back(builder.getDictionaryAttr(fields));
    }
    module->setAttr("vrc.host_allocations", builder.getArrayAttr(entries));
  }

  /// Replaces `chosen` in a copy of `module` and checks the frees, the
  /// reallocs and the eligibility of every object there. Fails with the
  /// sites `rejected` and why; succeeds with the frees to erase.
  LogicalResult check(ModuleOp module, const std::set<unsigned> &chosen,
                      std::map<unsigned, std::string> &rejected,
                      SmallVector<unsigned> &erasedFrees) {
    OwningOpRef<ModuleOp> copy(cast<ModuleOp>(module->clone()));
    SmallVector<Site, 0> sites = collectSites(*copy);
    decideOnce(*copy, sites);
    replace(*copy, sites, chosen);
    auto objectsOf = [&](const HostPointsTo &analysis) {
      llvm::DenseMap<HostMemoryObject *, unsigned> objects;
      for (unsigned index : chosen)
        if (Operation *global =
                SymbolTable::lookupSymbolIn(*copy, sites[index].object))
          objects[analysis.lookup(global)] = index;
      return objects;
    };

    // The chosen objects `pointer` may address, and whether it may address
    // anything else but null.
    auto reached =
        [&](const HostPointsTo &analysis,
            const llvm::DenseMap<HostMemoryObject *, unsigned> &objects,
            Value pointer, bool &other) {
          SmallVector<unsigned> indices;
          const HostPointsToSet &info = analysis.pointsTo(pointer);
          other = info.unknown;
          for (const auto &[object, offset] : info.targets) {
            if (!object)
              continue;
            if (auto found = objects.find(object); found != objects.end())
              indices.push_back(found->second);
            else
              other = true;
          }
          return indices;
        };

    // What every free receives, with the frees handed null meanwhile:
    // nano-malloc's free list would otherwise carry a static object into
    // every block malloc returns.
    SmallVector<func::CallOp> frees = callsOf(*copy, "free");
    SmallVector<Value> freed;
    OpBuilder builder(module.getContext());
    for (func::CallOp call : frees) {
      freed.push_back(call.getOperand(0));
      builder.setInsertionPoint(call);
      Value zero = arith::ConstantOp::create(builder, call.getLoc(),
                                             builder.getI32IntegerAttr(0));
      call->setOperand(0,
                       host::IntToPtrOp::create(
                           builder, call.getLoc(),
                           host::PtrType::get(module.getContext(), 0), zero));
    }
    HostPointsTo flows(*copy);
    flows.run();
    llvm::DenseMap<HostMemoryObject *, unsigned> objects = objectsOf(flows);
    SmallVector<unsigned> erasable;
    for (auto [index, pointer] : llvm::enumerate(freed)) {
      bool other;
      SmallVector<unsigned> indices = reached(flows, objects, pointer, other);
      if (indices.empty())
        continue;
      if (!other) {
        erasable.push_back(index);
        continue;
      }
      for (unsigned site : indices)
        rejected.try_emplace(site, "malloc_freed_with_other_memory");
    }
    for (func::CallOp call : callsOf(*copy, "realloc")) {
      bool other;
      for (unsigned site : reached(flows, objects, call.getOperand(0), other))
        rejected.try_emplace(site, "malloc_realloc_use");
    }
    if (!rejected.empty())
      return failure();

    // The program as it would be: the frees of static objects erased, every
    // other free handed what it frees.
    for (auto [index, call] : llvm::enumerate(frees)) {
      if (llvm::is_contained(erasable, index))
        call.erase();
      else
        call->setOperand(0, freed[index]);
    }
    HostPointsTo analysis(*copy);
    analysis.run();
    objects = objectsOf(analysis);
    for (auto [index, call] : llvm::enumerate(frees)) {
      if (llvm::is_contained(erasable, index))
        continue;
      bool other;
      for (unsigned site :
           reached(analysis, objects, call.getOperand(0), other))
        rejected.try_emplace(site, "malloc_freed_with_other_memory");
    }
    for (auto [object, index] : objects) {
      std::string reason = hostObjectUseReason(*object);
      if (reason.empty())
        reason = hostObjectAccessReason(analysis, *object, *sites[index].bytes);
      if (!reason.empty())
        rejected.try_emplace(index, std::move(reason));
    }
    if (!rejected.empty())
      return failure();
    erasedFrees = std::move(erasable);
    return success();
  }
};

} // namespace
} // namespace vrc
