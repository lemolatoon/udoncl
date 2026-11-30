// Clone Host functions per combination of the objects their pointer arguments
// reach, so that the placement in typed heaps sees each combination alone
// (docs/architecture/host-typed-heaps.md, stage 7).
//
// The points-to analysis of Host memory (VRC/Analysis/HostPointsTo.h) is
// context-insensitive. After the whole-program inliner only the functions
// kept out of line still have call sites (UDONCL_NOINLINE functions, the
// printf sinks of UdonLibC), and one parameter of such a function called on
// two buffers reaches both: a `p - start` of the callee relates two objects,
// and a buffer passed next to raw memory is `shared_with_raw_memory`, so
// both stay raw. A clone of the callee for each combination of the objects
// its call sites pass gives each clone one combination, and the calls
// inside the clones are specialized in turn, up to a fixed point.
//
// A combination lists, for each pointer argument, the objects it may reach
// and whether it may also reach `raw` memory: an address the analysis lost,
// an object the placement does not consider (an external global, a Udon
// variable), or one whose storage keeps it raw whatever reaches it. Call
// sites with equal combinations share one clone. A combination is cloned
// only when one of its objects is raw without clones, or was born in a
// clone (an alloca of a cloned caller): the others need nothing.
//
// Clones are kept only where they place an object. All clones are first made
// on a copy of the module, and the placement decisions are computed on it
// (decideHostObjectPlacement, the decisions of vrc-place-host-objects). A
// clone is kept when an object of its combination is placed there, and with
// it the clones its call sites are in. The kept clones are made again on a
// second copy, which replaces the module only when no object that was
// placed without clones stays raw; otherwise the module keeps no clone.
// Clones whose call sites can share one body are dropped again when the
// shared body places as much with fewer operations (two placed buffers
// cleared by one memset need no clone each).
//
// Not cloned: an export (Udon calls it with any address), a function called
// through a function pointer (a `vrc.function_id` target or a dispatcher:
// its call sites in the dispatchers merge every indirect call), a recursive
// function (no single activation per call site), one that may suspend (its
// frame and resume points are per function), and one whose body holds
// Device, async or other compiler-annotated operations, whose identity
// later passes keep per function. Call sites beyond the clone limit of a
// function or the growth limit of the module keep the original.
#include "VRC/Analysis/HostPointsTo.h"
#include "VRC/Conversion/HostObjectEligibility.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_SPECIALIZEHOSTOBJECTARGUMENTSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
namespace host = ::vrc::udonhl;

/// The clones the pass tries to drop again after keeping them.
constexpr unsigned maxPruneAttempts = 16;

/// Raw reasons of the storage itself, which no call site changes.
constexpr StringLiteral storageReasons[] = {
    "unsized_storage",       "unserializable_initializer",
    "symbol_referenced",     "address_in_scalar_initializer",
    "relocated_initializer", "dynamic_size",
};

/// Operations of the async runtime, whose frames and resume points are per
/// function.
constexpr StringLiteral asyncOperations[] = {
    "udonhl.spill_store",
    "udonhl.spill_load",
    "udonhl.frame_create",
    "udonhl.frame_store",
    "udonhl.frame_load",
    "udonhl.resume_dispatch",
    "udonhl.suspend",
    "udonhl.async_resume",
    "udonhl.async_resume_point",
    "udonhl.async_enter",
    "udonhl.async_bind_event",
};

/// Function attributes a clone may carry unchanged.
constexpr StringLiteral cloneableAttributes[] = {
    "vrc.llvm_function", "vrc.no_inline", "vrc.async_effect",
    "vrc.parameter_names"};

/// Operation attributes a clone may carry unchanged.
constexpr StringLiteral cloneableOperationAttributes[] = {
    "vrc.object_name", "vrc.raw_heap_reason"};

bool isCall(Operation *operation) {
  return isa<func::CallOp, host::CallOp>(operation);
}

StringRef calleeOf(Operation *call) {
  if (auto direct = dyn_cast<func::CallOp>(call))
    return direct.getCallee();
  return cast<host::CallOp>(call).getCallee();
}

OperandRange argumentsOf(Operation *call) {
  if (auto direct = dyn_cast<func::CallOp>(call))
    return direct.getArgOperands();
  return cast<host::CallOp>(call).getArgs();
}

void setCallee(Operation *call, StringRef name) {
  auto symbol = FlatSymbolRefAttr::get(call->getContext(), name);
  if (auto direct = dyn_cast<func::CallOp>(call))
    direct.setCalleeAttr(symbol);
  else
    cast<host::CallOp>(call).setCalleeAttr(symbol);
}

/// The operations of a function body: the measure of code growth.
uint64_t operationsOf(func::FuncOp function) {
  uint64_t count = 0;
  function.getBody().walk([&](Operation *) { ++count; });
  return count;
}

uint64_t operationsOf(ModuleOp module) {
  uint64_t count = 0;
  for (func::FuncOp function : module.getOps<func::FuncOp>())
    count += operationsOf(function);
  return count;
}

/// `<caller>:call<n>`: the call is the n-th call of its caller.
std::string siteName(Operation *call) {
  auto caller = call->getParentOfType<func::FuncOp>();
  unsigned index = 0;
  caller.walk([&](Operation *operation) {
    if (operation == call)
      return WalkResult::interrupt();
    if (isCall(operation))
      ++index;
    return WalkResult::advance();
  });
  return (caller.getSymName() + ":call" + Twine(index)).str();
}

/// The objects one pointer argument of a call site may reach.
struct ArgumentObjects {
  unsigned argument = 0;
  std::vector<std::string> objects;
  bool raw = false;
};

/// The objects every pointer argument of a call site may reach.
struct Combination {
  std::vector<ArgumentObjects> arguments;
  /// Equal for equal combinations.
  std::string key;
  /// Whether a clone may place one of its objects.
  bool wanted = false;
};

/// One clone made.
struct CloneRecord {
  /// The function it was cloned from, and the function the program had
  /// before any cloning.
  std::string function, root;
  std::string clone;
  Combination combination;
};

/// Call sites that keep the original function.
struct Fallback {
  std::string function, reason;
  std::vector<std::string> sites;
};

/// Clones functions of one module to a fixed point.
class Specializer {
public:
  /// Why a combination of a callee is not cloned, or empty when it is;
  /// null clones every wanted one.
  using Filter = std::function<std::string(StringRef callee, StringRef key)>;

  Specializer(ModuleOp module, const llvm::StringMap<std::string> &original,
              int64_t maxClones, uint64_t budget, Filter keep)
      : module(module), original(original), maxClones(maxClones),
        budget(budget), keep(std::move(keep)) {}

  /// Clones until nothing changes.
  void run() {
    for (unsigned round = 0; round < 32; ++round)
      if (!this->round(/*apply=*/true))
        return;
  }

  /// One round: analyzes the module and clones each callee whose call sites
  /// pass several combinations, one of them wanted. Returns the number of
  /// clones made, or with `apply` unset the number it would make.
  unsigned round(bool apply);

  std::vector<CloneRecord> clones;
  /// The combinations a limit kept from being cloned, with the limit.
  std::map<std::pair<std::string, std::string>, std::string> limited;
  /// The call sites that keep the original, by function and reason, named
  /// in the module as it is now.
  std::vector<Fallback> fallbacks() const {
    std::vector<Fallback> named;
    for (const PendingFallback &fallback : pending) {
      if (fallback.sites.empty())
        continue;
      Fallback entry{fallback.function, fallback.reason, {}};
      for (Operation *call : fallback.sites)
        entry.sites.push_back(siteName(call));
      llvm::sort(entry.sites);
      named.push_back(std::move(entry));
    }
    return named;
  }
  /// The function each clone was made from.
  llvm::StringMap<std::string> originOf;
  int64_t growth = 0;

  /// The function the program had before cloning that `name` comes from.
  std::string rootOf(StringRef name) const {
    std::string current = name.str();
    for (auto found = originOf.find(current); found != originOf.end();
         found = originOf.find(current))
      current = found->second;
    return current;
  }

  /// The object of the program before cloning that the object `name`
  /// comes from: an alloca of a clone comes from the alloca of the same
  /// position in its root.
  std::string originalObject(StringRef name) const {
    auto [function, position] = name.rsplit(':');
    if (position.empty() || !position.starts_with("alloca"))
      return name.str();
    return rootOf(function) + ":" + position.str();
  }

private:
  std::string objectName(HostMemoryObject *object) const;
  Combination combinationOf(const HostPointsTo &analysis, Operation *call);
  std::string exclusion(func::FuncOp callee, ArrayRef<Operation *> sites,
                        const llvm::DenseSet<Operation *> &recursive) const;
  std::string cloneName(func::FuncOp callee, const Combination &combination);
  void addFallback(StringRef function, StringRef reason,
                   ArrayRef<Operation *> sites);

  /// Call sites that keep the original. A site stays one: the filter, the
  /// limits and the exclusions do not change from round to round. A site
  /// in a function that is erased is not.
  struct PendingFallback {
    std::string function, reason;
    llvm::SetVector<Operation *> sites;
  };
  std::vector<PendingFallback> pending;

  ModuleOp module;
  const llvm::StringMap<std::string> &original;
  int64_t maxClones;
  uint64_t budget;
  Filter keep;
  llvm::StringMap<int64_t> clonesOfRoot;
};

std::string Specializer::objectName(HostMemoryObject *object) const {
  if (object->global)
    return object->global.getSymName().str();
  if (auto name =
          object->definition->getAttrOfType<StringAttr>("vrc.object_name"))
    return name.str();
  return "";
}

Combination Specializer::combinationOf(const HostPointsTo &analysis,
                                       Operation *call) {
  Combination combination;
  llvm::raw_string_ostream key(combination.key);
  for (auto [index, argument] : llvm::enumerate(argumentsOf(call))) {
    auto pointer = dyn_cast<host::PtrType>(argument.getType());
    if (!pointer || pointer.getAddressSpace() != 0)
      continue;
    const HostPointsToSet &info = analysis.pointsTo(argument);
    ArgumentObjects objects;
    objects.argument = index;
    objects.raw = info.unknown;
    for (const auto &[object, offset] : info.targets) {
      if (!object)
        continue;
      std::string name = objectName(object);
      std::string source = originalObject(name);
      auto decided = name.empty() ? original.end() : original.find(source);
      // An object the placement does not consider, or whose storage keeps
      // it raw, is raw memory to every clone.
      if (decided == original.end() ||
          llvm::is_contained(storageReasons, decided->second)) {
        objects.raw = true;
        continue;
      }
      // Raw without clones, or born in a clone.
      if (!decided->second.empty() || source != name)
        combination.wanted = true;
      objects.objects.push_back(std::move(name));
    }
    if (objects.objects.empty() && !objects.raw)
      continue;
    llvm::sort(objects.objects);
    objects.objects.erase(llvm::unique(objects.objects), objects.objects.end());
    key << index << '=';
    for (const std::string &name : objects.objects)
      key << name << ',';
    key << (objects.raw ? "raw" : "") << ';';
    combination.arguments.push_back(std::move(objects));
  }
  return combination;
}

std::string
Specializer::exclusion(func::FuncOp callee, ArrayRef<Operation *> sites,
                       const llvm::DenseSet<Operation *> &recursive) const {
  if (callee.isPublic())
    return "exported_callee";
  if (callee->hasAttr("vrc.function_id") ||
      callee->hasAttr("vrc.indirect_call_dispatch") ||
      llvm::any_of(sites, [](Operation *call) {
        return call->getParentOfType<func::FuncOp>()->hasAttr(
            "vrc.indirect_call_dispatch");
      }))
    return "indirect_call";
  if (recursive.contains(callee) || llvm::any_of(sites, [](Operation *call) {
        auto udon = dyn_cast<host::CallOp>(call);
        return udon && udon.getCallPolicy() == host::CallPolicy::Recursive;
      }))
    return "recursive_callee";
  auto effect = callee->getAttrOfType<StringAttr>("vrc.async_effect");
  if ((effect && effect.getValue() == "may_suspend") ||
      llvm::any_of(sites, [](Operation *call) {
        auto udon = dyn_cast<host::CallOp>(call);
        return udon && udon.getCallPolicy() == host::CallPolicy::MaySuspend;
      }))
    return "may_suspend_callee";
  for (NamedAttribute attribute : callee->getAttrs())
    if (attribute.getName().getValue().starts_with("vrc.") &&
        !llvm::is_contained(cloneableAttributes,
                            attribute.getName().getValue()))
      return "unsupported_callee";
  // Every other reference of the symbol than a call names the function
  // itself.
  if (auto uses = SymbolTable::getSymbolUses(callee, module)) {
    for (const SymbolTable::SymbolUse &use : *uses)
      if (!isCall(use.getUser()))
        return "unsupported_callee";
  } else {
    return "unsupported_callee";
  }
  WalkResult walk = callee.getBody().walk([&](Operation *operation) {
    StringRef dialect = operation->getName().getDialectNamespace();
    if (dialect == "vrc" || dialect == "vrcgpu" ||
        llvm::is_contained(asyncOperations,
                           operation->getName().getStringRef()))
      return WalkResult::interrupt();
    for (NamedAttribute attribute : operation->getDiscardableAttrs())
      if (attribute.getName().getValue().starts_with("vrc.") &&
          !llvm::is_contained(cloneableOperationAttributes,
                              attribute.getName().getValue()))
        return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return "unsupported_callee";
  return "";
}

std::string Specializer::cloneName(func::FuncOp callee,
                                   const Combination &combination) {
  std::string tag;
  for (const ArgumentObjects &argument : combination.arguments) {
    std::string part;
    for (const std::string &object : argument.objects)
      part += (part.empty() ? "" : "_") + object;
    if (argument.raw)
      part += part.empty() ? "raw" : "_raw";
    tag += (tag.empty() ? "" : "__") + part;
  }
  for (char &character : tag)
    if (!llvm::isAlnum(character) && character != '_')
      character = '_';
  if (tag.size() > 48)
    tag = "clone" + std::to_string(clonesOfRoot[rootOf(callee.getSymName())]);
  std::string base = (callee.getSymName() + "__" + tag).str();
  std::string name = base;
  for (unsigned suffix = 1; SymbolTable::lookupSymbolIn(module, name); ++suffix)
    name = base + "_" + std::to_string(suffix);
  return name;
}

void Specializer::addFallback(StringRef function, StringRef reason,
                              ArrayRef<Operation *> sites) {
  auto found = llvm::find_if(pending, [&](const PendingFallback &fallback) {
    return fallback.function == function && fallback.reason == reason;
  });
  if (found == pending.end()) {
    pending.push_back({function.str(), reason.str(), {}});
    found = std::prev(pending.end());
  }
  found->sites.insert(sites.begin(), sites.end());
}

/// The defined functions on a cycle of calls.
llvm::DenseSet<Operation *> recursiveFunctions(ModuleOp module) {
  llvm::DenseMap<Operation *, SmallVector<Operation *>> callees;
  SmallVector<Operation *> functions;
  for (func::FuncOp function : module.getOps<func::FuncOp>()) {
    if (function.isExternal())
      continue;
    functions.push_back(function);
    function.walk([&](Operation *operation) {
      if (!isCall(operation))
        return;
      if (auto callee = module.lookupSymbol<func::FuncOp>(calleeOf(operation)))
        if (!callee.isExternal())
          callees[function].push_back(callee);
    });
  }
  // Tarjan's strongly connected components.
  llvm::DenseSet<Operation *> recursive;
  llvm::DenseMap<Operation *, unsigned> index, low;
  llvm::DenseSet<Operation *> onStack;
  SmallVector<Operation *> stack;
  unsigned next = 0;
  std::function<void(Operation *)> visit = [&](Operation *function) {
    index[function] = low[function] = next++;
    stack.push_back(function);
    onStack.insert(function);
    for (Operation *callee : callees.lookup(function)) {
      if (callee == function)
        recursive.insert(function);
      if (!index.count(callee)) {
        visit(callee);
        low[function] = std::min(low[function], low[callee]);
      } else if (onStack.contains(callee)) {
        low[function] = std::min(low[function], index[callee]);
      }
    }
    if (low[function] != index[function])
      return;
    SmallVector<Operation *> component;
    Operation *member;
    do {
      member = stack.pop_back_val();
      onStack.erase(member);
      component.push_back(member);
    } while (member != function);
    if (component.size() > 1)
      recursive.insert(component.begin(), component.end());
  };
  for (Operation *function : functions)
    if (!index.count(function))
      visit(function);
  return recursive;
}

unsigned Specializer::round(bool apply) {
  nameHostAllocas(module);
  HostPointsTo analysis(module);
  analysis.run();
  llvm::DenseSet<Operation *> recursive = recursiveFunctions(module);

  // The call sites of every defined function, in program order.
  llvm::DenseMap<Operation *, SmallVector<Operation *>> sitesOf;
  module.walk([&](Operation *operation) {
    if (!isCall(operation))
      return;
    if (auto callee = module.lookupSymbol<func::FuncOp>(calleeOf(operation)))
      if (!callee.isExternal())
        sitesOf[callee].push_back(operation);
  });

  unsigned made = 0;
  // Functions cloned this round: the call sites in them belong to their
  // clones now, which the next round analyzes.
  llvm::DenseSet<Operation *> touched;
  SmallVector<func::FuncOp> unused;
  SmallVector<func::FuncOp> functions(module.getOps<func::FuncOp>());
  for (func::FuncOp callee : functions) {
    auto found = sitesOf.find(callee);
    if (found == sitesOf.end())
      continue;
    ArrayRef<Operation *> sites = found->second;
    // The call sites of each combination, in the order of their first one.
    std::vector<std::pair<Combination, SmallVector<Operation *>>> groups;
    for (Operation *call : sites) {
      Combination combination = combinationOf(analysis, call);
      auto group = llvm::find_if(groups, [&](const auto &entry) {
        return entry.first.key == combination.key;
      });
      if (group == groups.end())
        groups.push_back({std::move(combination), {call}});
      else
        group->second.push_back(call);
    }
    if (groups.size() < 2 || llvm::none_of(groups, [](const auto &group) {
          return group.first.wanted;
        }))
      continue;
    if (llvm::any_of(sites, [&](Operation *call) {
          return touched.contains(call->getParentOfType<func::FuncOp>());
        }))
      continue;
    SmallVector<Operation *> wantedSites;
    for (const auto &[combination, calls] : groups)
      if (combination.wanted)
        wantedSites.append(calls.begin(), calls.end());
    if (std::string reason = exclusion(callee, sites, recursive);
        !reason.empty()) {
      addFallback(callee.getSymName(), reason, wantedSites);
      continue;
    }
    std::string root = rootOf(callee.getSymName());
    uint64_t operations = operationsOf(callee);
    bool cloned = false;
    // The clones follow the callee in the order of their combinations.
    Operation *last = callee;
    for (auto &[combination, calls] : groups) {
      if (!combination.wanted)
        continue;
      if (keep)
        if (std::string reason = keep(callee.getSymName(), combination.key);
            !reason.empty()) {
          addFallback(callee.getSymName(), reason, calls);
          continue;
        }
      StringRef limit;
      if (clonesOfRoot.lookup(root) >= maxClones)
        limit = "clone_limit";
      else if (growth + static_cast<int64_t>(operations) >
               static_cast<int64_t>(budget))
        limit = "clone_growth_limit";
      if (!limit.empty()) {
        addFallback(callee.getSymName(), limit, calls);
        limited[{callee.getSymName().str(), combination.key}] = limit.str();
        continue;
      }
      ++made;
      if (!apply)
        continue;
      std::string name = cloneName(callee, combination);
      func::FuncOp clone = callee.clone();
      clone.setSymName(name);
      clone.setPrivate();
      OpBuilder builder(callee);
      builder.setInsertionPointAfter(last);
      builder.insert(clone);
      last = clone;
      for (Operation *call : calls)
        setCallee(call, name);
      growth += operations;
      ++clonesOfRoot[root];
      originOf[name] = callee.getSymName().str();
      clones.push_back(
          {callee.getSymName().str(), root, name, std::move(combination)});
      cloned = true;
    }
    if (!cloned)
      continue;
    touched.insert(callee);
    if (SymbolTable::symbolKnownUseEmpty(callee, module))
      unused.push_back(callee);
  }
  // A function every call of which moved to its clones is gone.
  for (func::FuncOp function : unused) {
    growth -= operationsOf(function);
    for (PendingFallback &fallback : pending)
      fallback.sites.remove_if([&](Operation *call) {
        return call->getParentOfType<func::FuncOp>() == function;
      });
    function.erase();
  }
  return made;
}

struct SpecializeHostObjectArgumentsPass
    : impl::SpecializeHostObjectArgumentsPassBase<
          SpecializeHostObjectArgumentsPass> {
  using Base::Base;

  /// The name of every object the placement considers, with why it stays
  /// raw (empty when placed).
  static llvm::StringMap<std::string> decide(ModuleOp module) {
    nameHostAllocas(module);
    HostPointsTo analysis(module);
    analysis.run();
    llvm::StringMap<std::string> decisions;
    for (HostObjectDecision &decision :
         decideHostObjectPlacement(module, analysis))
      decisions[decision.name] = std::move(decision.reason);
    return decisions;
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (module->hasAttr("vrc.host_function_clones"))
      return;
    uint64_t before = operationsOf(module);
    uint64_t budget = std::max<uint64_t>(
        static_cast<uint64_t>(std::max<int64_t>(growthFloor, 0)),
        before * static_cast<uint64_t>(std::max<int64_t>(maxGrowthPercent, 0)) /
            100);
    llvm::StringMap<std::string> original = decide(module);

    // Nothing to clone: no report.
    Specializer survey(module, original, maxClonesPerFunction, budget, {});
    if (!survey.round(/*apply=*/false)) {
      if (std::vector<Fallback> fallbacks = survey.fallbacks();
          !fallbacks.empty())
        report(module, before, budget, {}, fallbacks);
      return;
    }

    // Every clone, on a copy.
    OwningOpRef<ModuleOp> trial = cast<ModuleOp>(module->clone());
    Specializer all(*trial, original, maxClonesPerFunction, budget, {});
    all.run();
    llvm::StringMap<std::string> decided = decide(*trial);
    std::set<std::pair<std::string, std::string>> kept;
    std::function<void(StringRef)> keepClone = [&](StringRef clone) {
      auto record = llvm::find_if(all.clones, [&](const CloneRecord &entry) {
        return entry.clone == clone;
      });
      if (record == all.clones.end() ||
          !kept.insert({record->function, record->combination.key}).second)
        return;
      // The clones its call sites are in.
      if (auto function = trial->lookupSymbol<func::FuncOp>(clone))
        if (auto uses = SymbolTable::getSymbolUses(function, *trial))
          for (const SymbolTable::SymbolUse &use : *uses)
            keepClone(
                use.getUser()->getParentOfType<func::FuncOp>().getSymName());
      // The clone it was cloned from.
      keepClone(record->function);
    };
    for (const CloneRecord &record : all.clones)
      for (const ArgumentObjects &argument : record.combination.arguments)
        for (const std::string &object : argument.objects)
          if (auto found = decided.find(object);
              found != decided.end() && found->second.empty())
            keepClone(record.clone);

    // The kept clones, on a second copy that replaces the module when it
    // places every object placed without clones.
    struct Attempt {
      OwningOpRef<ModuleOp> module;
      std::unique_ptr<Specializer> specializer;
      /// The objects before cloning of which a copy is placed, and of which
      /// a copy stays raw.
      std::set<std::string> placed, raw;
      uint64_t operations = 0;
    };
    auto attempt = [&](Specializer::Filter filter) -> std::optional<Attempt> {
      Attempt result;
      result.module = cast<ModuleOp>(module->clone());
      result.specializer = std::make_unique<Specializer>(
          *result.module, original, maxClonesPerFunction, budget,
          std::move(filter));
      result.specializer->run();
      result.operations = operationsOf(*result.module);
      for (const auto &entry : decide(*result.module)) {
        std::string source = result.specializer->originalObject(entry.first());
        if (entry.second.empty()) {
          result.placed.insert(source);
          continue;
        }
        auto before = original.find(source);
        if (before != original.end() && before->second.empty())
          return std::nullopt;
        result.raw.insert(source);
      }
      return result;
    };
    // A combination the copy did not clone for a limit keeps that reason.
    auto rejected = [&](const std::pair<std::string, std::string> &entry) {
      auto limit = all.limited.find(entry);
      return limit != all.limited.end() ? limit->second
                                        : std::string("no_placement_unlocked");
    };
    auto keptOnly =
        [&](const std::set<std::pair<std::string, std::string>> &selected)
        -> Specializer::Filter {
      return [&, selected](StringRef callee, StringRef key) -> std::string {
        std::pair<std::string, std::string> entry{callee.str(), key.str()};
        return selected.count(entry) ? "" : rejected(entry);
      };
    };
    std::optional<Attempt> result = attempt(keptOnly(kept));
    // Per function instead of per combination: every wanted combination of
    // a function some kept clone comes from.
    if (!result && !kept.empty()) {
      std::set<std::string> functions;
      for (const auto &[function, key] : kept)
        functions.insert(function);
      result = attempt([&](StringRef callee, StringRef key) -> std::string {
        if (functions.count(callee.str()))
          return "";
        return rejected({callee.str(), key.str()});
      });
    } else if (result) {
      // Clones whose call sites can share one body place as much as apart:
      // the clones of a function are dropped together when the original,
      // shared by all their call sites, places as much with fewer
      // operations, and one clone is dropped when the original it rejoins
      // still has call sites of its own. The functions cloned last are tried
      // first, at most `maxPruneAttempts` tries.
      unsigned tries = 0;
      auto prune =
          [&](const std::set<std::pair<std::string, std::string>> &drop) {
            if (tries++ >= maxPruneAttempts)
              return false;
            std::set<std::pair<std::string, std::string>> fewer;
            std::set_difference(kept.begin(), kept.end(), drop.begin(),
                                drop.end(), std::inserter(fewer, fewer.end()));
            std::optional<Attempt> pruned = attempt(keptOnly(fewer));
            if (!pruned || pruned->operations >= result->operations ||
                !std::includes(pruned->placed.begin(), pruned->placed.end(),
                               result->placed.begin(), result->placed.end()) ||
                !std::includes(result->raw.begin(), result->raw.end(),
                               pruned->raw.begin(), pruned->raw.end()))
              return false;
            kept = std::move(fewer);
            result = std::move(pruned);
            return true;
          };
      std::vector<std::string> functions;
      for (const CloneRecord &record : llvm::reverse(all.clones))
        if (kept.count({record.function, record.combination.key}) &&
            !llvm::is_contained(functions, record.function))
          functions.push_back(record.function);
      for (const std::string &function : functions) {
        std::set<std::pair<std::string, std::string>> groups;
        for (const auto &entry : kept)
          if (entry.first == function)
            groups.insert(entry);
        if (groups.empty() || prune(groups))
          continue;
        auto shared = result->module->lookupSymbol<func::FuncOp>(function);
        if (!shared ||
            SymbolTable::symbolKnownUseEmpty(shared, *result->module))
          continue;
        for (const auto &entry : llvm::reverse(groups))
          prune({entry});
      }
    }
    if (!result) {
      // Kept nowhere, or a regression: the module keeps no clone.
      std::vector<Fallback> fallbacks;
      StringRef reason = kept.empty() ? "no_placement_unlocked"
                                      : "cloning_regressed_placement";
      for (const CloneRecord &record : all.clones)
        if (record.function == record.root)
          fallbacks.push_back({record.function, reason.str(), {}});
      fallbacks.erase(
          std::unique(fallbacks.begin(), fallbacks.end(),
                      [](const Fallback &left, const Fallback &right) {
                        return left.function == right.function;
                      }),
          fallbacks.end());
      numFallbacks += fallbacks.size();
      report(module, before, budget, {}, fallbacks);
      return;
    }
    module.getBodyRegion().takeBody(result->module->getBodyRegion());
    Specializer &specializer = *result->specializer;
    numClones += specializer.clones.size();
    std::vector<Fallback> fallbacks = specializer.fallbacks();
    for (const Fallback &fallback : fallbacks)
      numFallbacks += fallback.sites.size();
    report(module, before, budget, specializer.clones, fallbacks);
  }

  /// Records `vrc.host_function_clones`.
  void report(ModuleOp module, uint64_t before, uint64_t budget,
              ArrayRef<CloneRecord> clones, ArrayRef<Fallback> fallbacks) {
    Builder builder(module.getContext());
    auto integer = [&](StringRef name, int64_t value) {
      return builder.getNamedAttr(name, builder.getI64IntegerAttr(value));
    };
    auto string = [&](StringRef name, StringRef value) {
      return builder.getNamedAttr(name, builder.getStringAttr(value));
    };
    auto strings = [&](StringRef name, ArrayRef<std::string> values) {
      SmallVector<Attribute> attributes;
      for (const std::string &value : values)
        attributes.push_back(builder.getStringAttr(value));
      return builder.getNamedAttr(name, builder.getArrayAttr(attributes));
    };
    SmallVector<Attribute> cloneEntries;
    for (const CloneRecord &record : clones) {
      auto clone = module.lookupSymbol<func::FuncOp>(record.clone);
      // A clone cloned again is gone; its clones are listed.
      if (!clone)
        continue;
      std::vector<std::string> sites;
      if (auto uses = SymbolTable::getSymbolUses(clone, module))
        for (const SymbolTable::SymbolUse &use : *uses)
          sites.push_back(siteName(use.getUser()));
      llvm::sort(sites);
      SmallVector<Attribute> combination;
      // `raw`, a unit (true in JSON), when the argument may also reach raw
      // memory.
      for (const ArgumentObjects &argument : record.combination.arguments) {
        SmallVector<NamedAttribute> fields{
            integer("argument", argument.argument),
            strings("objects", argument.objects)};
        if (argument.raw)
          fields.push_back(builder.getNamedAttr("raw", builder.getUnitAttr()));
        combination.push_back(builder.getDictionaryAttr(fields));
      }
      cloneEntries.push_back(builder.getDictionaryAttr(
          {string("function", record.root),
           string("cloned_from", record.function),
           string("clone", record.clone),
           builder.getNamedAttr("combination",
                                builder.getArrayAttr(combination)),
           strings("call_sites", sites),
           integer("operations", operationsOf(clone))}));
    }
    SmallVector<Attribute> fallbackEntries;
    for (const Fallback &fallback : fallbacks)
      fallbackEntries.push_back(
          builder.getDictionaryAttr({string("function", fallback.function),
                                     string("reason", fallback.reason),
                                     strings("call_sites", fallback.sites)}));
    module->setAttr(
        "vrc.host_function_clones",
        builder.getDictionaryAttr(
            {builder.getNamedAttr("clones", builder.getArrayAttr(cloneEntries)),
             builder.getNamedAttr("fallbacks",
                                  builder.getArrayAttr(fallbackEntries)),
             integer("operations_before", before),
             integer("operations_after", operationsOf(module)),
             integer("max_clones_per_function", maxClonesPerFunction),
             integer("max_growth_percent", maxGrowthPercent),
             integer("growth_floor", growthFloor),
             integer("growth_budget", budget)}));
  }
};

} // namespace
} // namespace vrc
