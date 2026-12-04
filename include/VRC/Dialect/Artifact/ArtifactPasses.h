#pragma once

#include "VRC/Dialect/Artifact/ArtifactDialect.h"
#include "mlir/Pass/Pass.h"

namespace vrc::artifact {

/// Set the package's typed frame budget mode without lowering either module.
std::unique_ptr<mlir::Pass>
createConfigureAsyncBudgetPass(AsyncBudgetMode mode);

} // namespace vrc::artifact
