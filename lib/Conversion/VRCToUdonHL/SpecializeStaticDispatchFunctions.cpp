#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_SPECIALIZESTATICDISPATCHFUNCTIONSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {

constexpr StringLiteral provenanceAttribute =
    "vrc.static_device_resource_provenance";
constexpr StringLiteral operandProvenanceAttribute =
    "vrc.static_device_operand_provenance";
constexpr StringLiteral callSiteAttribute = "vrc.static_device_call_site";
/// The provenance attributes of operations and functions: lists of
/// `{index, cases}` whose cases name the call path they hold on.
constexpr StringLiteral caseAttributes[] = {
    "vrc.static_device_operand_provenance",
    "vrc.static_device_result_provenance",
    "vrc.static_device_argument_provenance",
    "vrc.static_device_function_result_provenance",
};
constexpr StringLiteral cloneSuffix = ".__udoncl_dispatch_site_";

/// The argument of `function` a dispatch resource `value` is: through the
/// casts between a buffer and its OpenCL token and the physical token of a
/// cl_mem, as vrc-resolve-static-kernel-bindings traces it.
std::optional<unsigned> dispatchedArgument(func::FuncOp function, Value value) {
  for (unsigned depth = 0; depth < 16; ++depth) {
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      if (argument.getOwner() != &function.getBody().front())
        return std::nullopt;
      return argument.getArgNumber();
    }
    if (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
      if (cast.getInputs().size() != 1)
        return std::nullopt;
      value = cast.getInputs().front();
      continue;
    }
    auto token = value.getDefiningOp<func::CallOp>();
    if (!token || token.getCallee() != "udoncl_mem_physical_token" ||
        token.getNumOperands() != 1)
      return std::nullopt;
    value = token.getOperand(0);
  }
  return std::nullopt;
}

/// The one allocation the resource provenance of `call` names for operand
/// `index`, or nothing when it names none, several, or an unknown resource.
/// A possibly null handle still names its allocation, as the binding
/// resolution of a function argument accepts it.
std::optional<int64_t> callerIdentity(func::CallOp call, unsigned index) {
  auto provenance = call->getAttrOfType<ArrayAttr>(operandProvenanceAttribute);
  if (!provenance)
    return std::nullopt;
  for (Attribute attribute : provenance) {
    auto operand = dyn_cast<DictionaryAttr>(attribute);
    auto operandIndex =
        operand ? operand.getAs<IntegerAttr>("index") : IntegerAttr();
    if (!operandIndex || operandIndex.getInt() != static_cast<int64_t>(index))
      continue;
    auto cases = operand.getAs<ArrayAttr>("cases");
    if (!cases || cases.empty())
      return std::nullopt;
    std::optional<int64_t> identity;
    for (Attribute caseAttribute : cases) {
      auto resourceCase = dyn_cast<DictionaryAttr>(caseAttribute);
      auto unknown =
          resourceCase ? resourceCase.getAs<BoolAttr>("unknown") : BoolAttr();
      auto ids = resourceCase ? resourceCase.getAs<ArrayAttr>("resource_ids")
                              : ArrayAttr();
      if (!unknown || unknown.getValue() || !ids || ids.size() != 1)
        return std::nullopt;
      auto id = dyn_cast<IntegerAttr>(ids[0]);
      if (!id || id.getInt() < 0 || (identity && *identity != id.getInt()))
        return std::nullopt;
      identity = id.getInt();
    }
    return identity;
  }
  return std::nullopt;
}

/// One frame of a provenance call path: the call of `callee` that is its
/// `occurrence` in `caller`, both named by their original symbols.
struct Frame {
  StringAttr callee;
  StringAttr caller;
  int64_t occurrence = 0;

  bool operator==(const Frame &other) const {
    return callee == other.callee && caller == other.caller &&
           occurrence == other.occurrence;
  }
};

std::optional<Frame> pathFrame(Attribute attribute) {
  auto frame = dyn_cast<DictionaryAttr>(attribute);
  auto callee = frame ? frame.getAs<FlatSymbolRefAttr>("callee") : nullptr;
  auto caller = frame ? frame.getAs<FlatSymbolRefAttr>("caller") : nullptr;
  auto occurrence = frame ? frame.getAs<IntegerAttr>("occurrence") : nullptr;
  if (!callee || !caller || !occurrence)
    return std::nullopt;
  return Frame{callee.getAttr(), caller.getAttr(), occurrence.getInt()};
}

/// A context a copy of a function is entered in: through the call `frame`,
/// after a call path that ends with `prefix`.
struct Entry {
  SmallVector<Frame> prefix;
  Frame frame;
};

/// Whether `path` enters `function`.
bool pathEnters(ArrayAttr path, StringAttr function) {
  return llvm::any_of(path, [&](Attribute attribute) {
    std::optional<Frame> frame = pathFrame(attribute);
    return frame && frame->callee == function;
  });
}

/// Whether `path` enters `function` through one of `entries`.
bool pathEntersThrough(ArrayAttr path, StringAttr function,
                       ArrayRef<Entry> entries) {
  for (auto [position, attribute] : llvm::enumerate(path)) {
    std::optional<Frame> frame = pathFrame(attribute);
    if (!frame || frame->callee != function)
      continue;
    for (const Entry &entry : entries) {
      if (!(entry.frame == *frame) || entry.prefix.size() > position)
        continue;
      bool suffix = true;
      for (auto [offset, expected] : llvm::enumerate(entry.prefix)) {
        std::optional<Frame> actual =
            pathFrame(path[position - entry.prefix.size() + offset]);
        if (!actual || !(*actual == expected)) {
          suffix = false;
          break;
        }
      }
      if (suffix)
        return true;
    }
  }
  return false;
}

/// `attribute`, a provenance list, without the cases of the paths that enter
/// `function` other than through `entries`: they do not hold in a copy of it
/// that only those calls enter.
Attribute filterCases(Attribute attribute, StringAttr function,
                      ArrayRef<Entry> entries) {
  auto list = dyn_cast<ArrayAttr>(attribute);
  if (!list)
    return attribute;
  MLIRContext *context = attribute.getContext();
  SmallVector<Attribute> operands;
  for (Attribute operandAttribute : list) {
    auto operand = dyn_cast<DictionaryAttr>(operandAttribute);
    auto cases = operand ? operand.getAs<ArrayAttr>("cases") : nullptr;
    if (!cases) {
      operands.push_back(operandAttribute);
      continue;
    }
    SmallVector<Attribute> kept;
    for (Attribute caseAttribute : cases) {
      auto resourceCase = dyn_cast<DictionaryAttr>(caseAttribute);
      auto path =
          resourceCase ? resourceCase.getAs<ArrayAttr>("call_path") : nullptr;
      if (!path || !pathEnters(path, function) ||
          pathEntersThrough(path, function, entries))
        kept.push_back(caseAttribute);
    }
    NamedAttrList fields(operand);
    fields.set("cases", ArrayAttr::get(context, kept));
    operands.push_back(fields.getDictionary(context));
  }
  return ArrayAttr::get(context, operands);
}

/// The (call path, allocation) of every case of operand `index` of `call`,
/// when each case names one known allocation.
std::optional<SmallVector<std::pair<ArrayAttr, int64_t>>>
knownCases(func::CallOp call, unsigned index) {
  auto provenance = call->getAttrOfType<ArrayAttr>(operandProvenanceAttribute);
  if (!provenance)
    return std::nullopt;
  for (Attribute attribute : provenance) {
    auto operand = dyn_cast<DictionaryAttr>(attribute);
    auto operandIndex =
        operand ? operand.getAs<IntegerAttr>("index") : IntegerAttr();
    if (!operandIndex || operandIndex.getInt() != static_cast<int64_t>(index))
      continue;
    auto cases = operand.getAs<ArrayAttr>("cases");
    if (!cases || cases.empty())
      return std::nullopt;
    SmallVector<std::pair<ArrayAttr, int64_t>> result;
    for (Attribute caseAttribute : cases) {
      auto resourceCase = dyn_cast<DictionaryAttr>(caseAttribute);
      auto unknown =
          resourceCase ? resourceCase.getAs<BoolAttr>("unknown") : BoolAttr();
      auto ids = resourceCase ? resourceCase.getAs<ArrayAttr>("resource_ids")
                              : ArrayAttr();
      auto path =
          resourceCase ? resourceCase.getAs<ArrayAttr>("call_path") : nullptr;
      if (!unknown || unknown.getValue() || !ids || ids.size() != 1 || !path)
        return std::nullopt;
      auto id = dyn_cast<IntegerAttr>(ids[0]);
      if (!id || id.getInt() < 0)
        return std::nullopt;
      result.push_back({path, id.getInt()});
    }
    return result;
  }
  return std::nullopt;
}

/// The direct callers of `function` in module order, or nothing when another
/// use names it. The call sites and the call paths of the resource provenance
/// name a function without using it.
std::optional<SmallVector<func::CallOp>> directCallers(func::FuncOp function,
                                                       ModuleOp module) {
  std::optional<SymbolTable::UseRange> uses =
      SymbolTable::getSymbolUses(function, module);
  if (!uses)
    return std::nullopt;
  StringAttr symbol = function.getSymNameAttr();
  llvm::SmallPtrSet<Operation *, 8> callers;
  for (const SymbolTable::SymbolUse &use : *uses) {
    Operation *user = use.getUser();
    auto call = dyn_cast<func::CallOp>(user);
    for (NamedAttribute attribute : user->getAttrs()) {
      StringRef attributeName = attribute.getName().getValue();
      if ((call && attributeName == "callee") ||
          attributeName == callSiteAttribute ||
          llvm::is_contained(caseAttributes, attributeName))
        continue;
      bool names = false;
      attribute.getValue().walk([&](SymbolRefAttr reference) {
        names |= reference.getRootReference() == symbol;
      });
      if (names)
        return std::nullopt;
    }
    if (call && call.getCallee() == symbol.getValue())
      callers.insert(call);
  }
  SmallVector<func::CallOp> ordered;
  module.walk([&](func::CallOp call) {
    if (callers.contains(call))
      ordered.push_back(call);
  });
  return ordered;
}

/// A copy of `function` named `<name>.__udoncl_dispatch_site_<n>`, inserted
/// after `insertAfter`, which then names the copy.
func::FuncOp cloneFunction(ModuleOp module, SymbolTable &symbols,
                           func::FuncOp function, unsigned &site,
                           Operation *&insertAfter) {
  std::string name;
  do
    name = (Twine(function.getSymName()) + cloneSuffix + Twine(++site)).str();
  while (symbols.lookup(name));
  auto clone = cast<func::FuncOp>(function->clone());
  clone.setSymName(name);
  clone->removeAttr("vrc.llvm_function");
  module.getBody()->getOperations().insertAfter(Block::iterator(insertAfter),
                                                clone);
  symbols.insert(clone, Block::iterator(clone.getOperation()));
  insertAfter = clone;
  return clone;
}

using Candidates = SmallVector<std::pair<func::FuncOp, std::set<unsigned>>>;

/// Clones the Host helpers between the launches and the roots for the static
/// buffers of their call sites. A launch inside a helper on a buffer the
/// helper was passed (`void f(cl_mem m) { ... launch on m ... }`) calls a
/// dispatching function with a buffer whose provenance has one case per call
/// path through the helper. The helper is cloned for every further
/// combination of allocations its call sites give those launches, and the
/// provenance inside each copy keeps only the cases of the call sites that
/// call it, so each launch in a copy names one allocation. Helpers are
/// visited callers first, so a helper called by another is told apart by the
/// copy of the outer helper that calls it.
void specializeHelpers(ModuleOp module, SymbolTable &symbols,
                       const Candidates &candidates) {
  llvm::SmallPtrSet<Operation *, 8> dispatching;
  for (const auto &[function, arguments] : candidates)
    dispatching.insert(function);

  // The launches whose buffer is a different known allocation on different
  // call paths.
  auto ambiguousLaunches = [&] {
    SmallVector<std::pair<func::CallOp, unsigned>> launches;
    for (const auto &[function, arguments] : candidates) {
      std::optional<SmallVector<func::CallOp>> callers =
          directCallers(function, module);
      if (!callers)
        continue;
      for (func::CallOp call : *callers)
        for (unsigned argument : arguments)
          if (!callerIdentity(call, argument) && knownCases(call, argument))
            launches.push_back({call, argument});
    }
    return launches;
  };
  SmallVector<std::pair<func::CallOp, unsigned>> launches = ambiguousLaunches();
  if (launches.empty())
    return;

  // The defined functions, callers first. A recursive call graph is left
  // alone.
  llvm::DenseMap<Operation *, SmallVector<func::FuncOp>> callees;
  SmallVector<func::FuncOp> functions;
  for (func::FuncOp function : module.getOps<func::FuncOp>()) {
    if (function.isExternal())
      continue;
    functions.push_back(function);
    function.walk([&](func::CallOp call) {
      if (auto callee = symbols.lookup<func::FuncOp>(call.getCallee()))
        if (!callee.isExternal())
          callees[function].push_back(callee);
    });
  }
  SmallVector<func::FuncOp> order;
  enum class Mark { Visiting, Done };
  llvm::DenseMap<Operation *, Mark> marks;
  bool recursive = false;
  std::function<void(func::FuncOp)> visit = [&](func::FuncOp function) {
    auto [found, inserted] = marks.try_emplace(function, Mark::Visiting);
    if (!inserted) {
      recursive |= found->second == Mark::Visiting;
      return;
    }
    for (func::FuncOp callee : callees.lookup(function))
      visit(callee);
    marks[function] = Mark::Done;
    order.push_back(function);
  };
  for (func::FuncOp function : functions)
    visit(function);
  if (recursive)
    return;
  std::reverse(order.begin(), order.end());

  // The original symbol of every copy, and the contexts a copy is entered in
  // (every context when absent).
  llvm::DenseMap<Operation *, StringAttr> origins;
  llvm::DenseMap<Operation *, SmallVector<Entry>> contexts;
  auto origin = [&](func::FuncOp function) {
    return origins.lookup(function) ? origins.lookup(function)
                                    : function.getSymNameAttr();
  };

  for (func::FuncOp function : order) {
    if (!function.isPrivate() || dispatching.contains(function))
      continue;
    std::optional<SmallVector<func::CallOp>> callers =
        directCallers(function, module);
    if (!callers || callers->size() < 2)
      continue;
    StringAttr name = origin(function);

    // A caller enters the function through its call site, in the contexts of
    // the copy that holds the call. Its key is the allocations each ambiguous
    // launch names on the paths through it.
    std::map<std::vector<std::set<int64_t>>, SmallVector<func::CallOp>> groups;
    SmallVector<std::vector<std::set<int64_t>>> keys;
    llvm::DenseMap<Operation *, SmallVector<Entry>> callerEntries;
    bool resolved = true;
    for (func::CallOp call : *callers) {
      auto site = call->getAttrOfType<DictionaryAttr>(callSiteAttribute);
      auto occurrence = site ? site.getAs<IntegerAttr>("occurrence") : nullptr;
      auto parent = call->getParentOfType<func::FuncOp>();
      if (!occurrence || !parent) {
        resolved = false;
        break;
      }
      Frame frame{name, origin(parent), occurrence.getInt()};
      SmallVector<Entry> &entries = callerEntries[call];
      auto parentContexts = contexts.find(parent);
      if (parentContexts == contexts.end())
        entries.push_back(Entry{{}, frame});
      else
        for (const Entry &context : parentContexts->second) {
          Entry entry{context.prefix, frame};
          entry.prefix.push_back(context.frame);
          entries.push_back(std::move(entry));
        }
      std::vector<std::set<int64_t>> key;
      for (const auto &[launch, argument] : launches) {
        std::set<int64_t> ids;
        auto cases = knownCases(launch, argument);
        for (const auto &[path, id] : *cases)
          if (pathEntersThrough(path, name, entries))
            ids.insert(id);
        key.push_back(std::move(ids));
      }
      auto [found, inserted] = groups.try_emplace(key);
      if (inserted)
        keys.push_back(key);
      found->second.push_back(call);
    }
    if (!resolved || groups.size() < 2)
      continue;

    // The first combination keeps the function; every further one calls a
    // copy of it. Each copy keeps the cases of the call sites that call it.
    Operation *insertAfter = function;
    unsigned site = 0;
    SmallVector<func::FuncOp> copies = {function};
    for (size_t index = 1; index < keys.size(); ++index)
      copies.push_back(
          cloneFunction(module, symbols, function, site, insertAfter));
    for (auto [copy, key] : llvm::zip_equal(copies, keys)) {
      SmallVector<Entry> entries;
      for (func::CallOp call : groups[key]) {
        llvm::append_range(entries, callerEntries[call]);
        if (copy != function)
          call.setCallee(copy.getSymName());
      }
      copy->walk([&](Operation *operation) {
        for (StringLiteral attributeName : caseAttributes)
          if (Attribute attribute = operation->getAttr(attributeName))
            operation->setAttr(attributeName,
                               filterCases(attribute, name, entries));
      });
      origins[copy] = name;
      contexts[copy] = std::move(entries);
    }
    launches = ambiguousLaunches();
    if (launches.empty())
      return;
  }
}

struct SpecializeStaticDispatchFunctionsPass
    : impl::SpecializeStaticDispatchFunctionsPassBase<
          SpecializeStaticDispatchFunctionsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!module->hasAttr(provenanceAttribute))
      return;
    SymbolTable symbols(module);

    // The defined private functions whose dispatches read or write their own
    // arguments, with those argument numbers, in module order.
    Candidates candidates;
    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
      if (function.isExternal() || !function.isPrivate())
        continue;
      std::set<unsigned> arguments;
      function.walk([&](::vrc::vrc::DispatchOp dispatch) {
        for (Value resource : dispatch.getResources())
          if (std::optional<unsigned> argument =
                  dispatchedArgument(function, resource))
            arguments.insert(*argument);
      });
      if (!arguments.empty())
        candidates.push_back({function, std::move(arguments)});
    }

    // A launch inside a Host helper names the buffers of its caller once the
    // helper is cloned per call site.
    specializeHelpers(module, symbols, candidates);

    for (auto &[function, arguments] : candidates) {
      // Only direct calls may name the function; each caller's buffers are
      // its key.
      std::optional<SmallVector<func::CallOp>> callers =
          directCallers(function, module);
      if (!callers || callers->size() < 2)
        continue;
      std::map<std::vector<int64_t>, SmallVector<func::CallOp>> groups;
      SmallVector<std::vector<int64_t>> order;
      bool resolved = true;
      for (func::CallOp call : *callers) {
        std::vector<int64_t> key;
        for (unsigned argument : arguments) {
          std::optional<int64_t> identity = callerIdentity(call, argument);
          if (!identity) {
            resolved = false;
            break;
          }
          key.push_back(*identity);
        }
        if (!resolved)
          break;
        auto [found, inserted] = groups.try_emplace(key);
        if (inserted)
          order.push_back(key);
        found->second.push_back(call);
      }
      if (!resolved || groups.size() < 2)
        continue;

      // The first combination keeps the function; every further one calls a
      // clone of it.
      Operation *insertAfter = function;
      unsigned site = 0;
      for (const std::vector<int64_t> &key : llvm::drop_begin(order)) {
        func::FuncOp clone =
            cloneFunction(module, symbols, function, site, insertAfter);
        for (func::CallOp call : groups[key])
          call.setCallee(clone.getSymName());
      }
    }
  }
};

} // namespace
} // namespace vrc
