#include "ONNXHostGraph.h"
#include "ONNXHostMaterialization.h"
#include "ONNXHostPlan.h"
#include "VRC/Conversion/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_CLEANUPONNXHOSTSOURCEPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
struct CleanupONNXHostSourcePass
    : impl::CleanupONNXHostSourcePassBase<CleanupONNXHostSourcePass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (module->hasAttr(onnxHostSourceCleanedAttr)) {
      module.emitError("ONNX Host source has already been cleaned");
      signalPassFailure();
      return;
    }
    if (!module->hasAttr(onnxHostFinalizedAttr)) {
      module.emitError("ONNX Host source cleanup requires finalization");
      signalPassFailure();
      return;
    }

    llvm::SmallPtrSet<Operation *, 16> sources;
    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
      if (function.getSymName() == "main_graph" ||
          function->hasAttr(onnxHostSourceAttr) ||
          (function->hasAttr("udon.onnx.operation") &&
           function->hasAttr("udon.onnx.provider")) ||
          function->hasAttr("udoncl.static_tensor"))
        sources.insert(function);
    }
    if (!sources.empty()) {
      llvm::SmallDenseMap<StringAttr, Operation *, 16> retainedUsers;
      for (Operation *source : sources)
        retainedUsers.try_emplace(SymbolTable::getSymbolName(source), nullptr);

      // All sources are top-level symbols in this region. Look for their
      // flat and qualified references in a single walk of this scope.
      auto uses = SymbolTable::getSymbolUses(&module.getBodyRegion());
      if (!uses) {
        (*sources.begin())
            ->emitError("cannot prove ONNX Host source symbol uses");
        signalPassFailure();
        return;
      }
      for (const SymbolTable::SymbolUse &use : *uses) {
        auto retained =
            retainedUsers.find(use.getSymbolRef().getRootReference());
        if (retained == retainedUsers.end() || retained->second)
          continue;
        Operation *owner = use.getUser();
        while (owner && owner != module && !sources.contains(owner))
          owner = owner->getParentOp();
        if (!owner || owner == module)
          retained->second = use.getUser();
      }
      for (Operation *source : sources) {
        if (Operation *user =
                retainedUsers.lookup(SymbolTable::getSymbolName(source))) {
          auto diagnostic = source->emitError()
                            << "ONNX Host source symbol remains referenced by "
                            << user->getName();
          if (auto function = user->getParentOfType<func::FuncOp>())
            diagnostic << " in @" << function.getSymName();
          signalPassFailure();
          return;
        }
      }
    }
    for (Operation *source : sources)
      source->erase();
    module->removeAttr(hostGraphValidatedAttr);
    module->removeAttr(hostGraphPlanAttr);
    module->removeAttr(onnxHostGlobalsMaterializedAttr);
    module->removeAttr(onnxHostModelRegistryMaterializedAttr);
    module->removeAttr(onnxHostMetadataAttachedAttr);
    module->setAttr(onnxHostSourceCleanedAttr,
                    UnitAttr::get(module.getContext()));
  }
};
} // namespace
} // namespace vrc
