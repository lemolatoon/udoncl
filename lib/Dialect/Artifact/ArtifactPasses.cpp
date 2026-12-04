#include "VRC/Dialect/Artifact/ArtifactPasses.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace vrc::artifact {
namespace {

struct ConfigureAsyncBudgetPass
    : PassWrapper<ConfigureAsyncBudgetPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConfigureAsyncBudgetPass)

  explicit ConfigureAsyncBudgetPass(AsyncBudgetMode mode) : mode(mode) {}

  StringRef getArgument() const override {
    return "artifact-configure-async-budget";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    Block &body = *module.getBody();
    if (!llvm::hasSingleElement(body) ||
        !isa<LinkedOp, FinalizedOp>(body.front())) {
      module.emitOpError("expected one linked or finalized artifact");
      return signalPassFailure();
    }
    auto packages = body.front().getRegion(0).getOps<PackageOp>();
    if (!llvm::hasSingleElement(packages)) {
      module.emitOpError("expected one artifact package");
      return signalPassFailure();
    }
    PackageOp package = *packages.begin();
    if (mode == AsyncBudgetMode::Local)
      package.removeAsyncBudgetModeAttr();
    else
      package.setAsyncBudgetModeAttr(
          AsyncBudgetModeAttr::get(package.getContext(), mode));
  }

  AsyncBudgetMode mode;
};

} // namespace

std::unique_ptr<Pass> createConfigureAsyncBudgetPass(AsyncBudgetMode mode) {
  return std::make_unique<ConfigureAsyncBudgetPass>(mode);
}

} // namespace vrc::artifact
