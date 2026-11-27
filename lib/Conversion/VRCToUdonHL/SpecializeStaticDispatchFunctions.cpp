#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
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
    SmallVector<std::pair<func::FuncOp, std::set<unsigned>>> candidates;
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

    for (auto &[function, arguments] : candidates) {
      // Only direct calls may name the function; each caller's buffers are
      // its key.
      std::optional<SymbolTable::UseRange> uses =
          SymbolTable::getSymbolUses(function, module);
      if (!uses)
        continue;
      SmallVector<func::CallOp> callers;
      bool onlyCalls = true;
      for (const SymbolTable::SymbolUse &use : *uses) {
        auto call = dyn_cast<func::CallOp>(use.getUser());
        if (!call || call.getCallee() != function.getSymName())
          onlyCalls = false;
        else
          callers.push_back(call);
      }
      if (!onlyCalls || callers.size() < 2)
        continue;
      std::map<std::vector<int64_t>, SmallVector<func::CallOp>> groups;
      SmallVector<std::vector<int64_t>> order;
      bool resolved = true;
      for (func::CallOp call : callers) {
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
        std::string name;
        do
          name = (Twine(function.getSymName()) + cloneSuffix + Twine(++site))
                     .str();
        while (symbols.lookup(name));
        auto clone = cast<func::FuncOp>(function->clone());
        clone.setSymName(name);
        clone->removeAttr("vrc.llvm_function");
        module.getBody()->getOperations().insertAfter(
            Block::iterator(insertAfter), clone);
        symbols.insert(clone, Block::iterator(clone.getOperation()));
        insertAfter = clone;
        for (func::CallOp call : groups[key])
          call.setCallee(clone.getSymName());
      }
    }
  }
};

} // namespace
} // namespace vrc
