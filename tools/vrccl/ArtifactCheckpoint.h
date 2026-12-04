#pragma once

#include "VRC/Dialect/Artifact/ArtifactDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/Support/JSON.h"
#include <map>
#include <optional>

namespace udoncl {

struct ArtifactTensorSidecar {
  std::string relativePath;
  std::string absolutePath;
};

struct ArtifactCheckpoint {
  mlir::OwningOpRef<mlir::ModuleOp> root;
  mlir::ModuleOp host;
  mlir::ModuleOp device;
  vrc::artifact::PackageOp package;
  llvm::json::Object manifest;
  llvm::SmallVector<int64_t> captureSites;
  std::map<int64_t, ArtifactTensorSidecar> tensorPaths;
  std::map<std::string, std::string> diagnosticPaths;
  bool includeIntermediateIR = true;
  mlir::ArrayAttr staticTensors;
};

struct ArtifactDiagnosticIR {
  llvm::StringRef path;
  int64_t byteLength;
};

/// The checkpoint retains typed package records and both executable modules.
/// Static tensor arrays contain metadata only. Their payload paths are supplied
/// relative to the checkpoint and the caller publishes the corresponding files.
mlir::FailureOr<std::string> createArtifactCheckpoint(
    bool finalized, mlir::ModuleOp host, mlir::ModuleOp device,
    llvm::json::Object manifest, llvm::ArrayRef<int64_t> captureSites,
    mlir::ArrayAttr staticTensors, bool includeIntermediateIR,
    llvm::ArrayRef<ArtifactDiagnosticIR> diagnostics,
    vrc::artifact::AsyncBudgetMode budgetMode);

/// Omit the phase requirement to accept either linked or finalized input.
mlir::FailureOr<ArtifactCheckpoint>
readArtifactCheckpoint(llvm::StringRef path,
                       std::optional<bool> requireFinalized,
                       mlir::MLIRContext &context);

std::string staticTensorPath(int64_t id);

} // namespace udoncl
