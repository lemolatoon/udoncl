#ifndef VRC_ANALYSIS_HOSTSTORAGELIVENESS_H
#define VRC_ANALYSIS_HOSTSTORAGELIVENESS_H

#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/FunctionExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>
#include <string>

namespace vrc {

struct HostStorageInterference {
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Value>>
      functionValues;
  llvm::DenseMap<mlir::Operation *,
                 llvm::SmallVector<llvm::SmallVector<mlir::Value>>>
      simultaneousValueGroups;
  llvm::DenseMap<mlir::Operation *, std::string> operationIds;
  llvm::DenseMap<mlir::Value, std::string> valueIds;
  llvm::DenseMap<mlir::Value, std::string> storageKeys;
  llvm::DenseMap<mlir::Value, unsigned> ordinals;
  llvm::DenseMap<mlir::Value, llvm::DenseSet<mlir::Value>> interference;
};

/// Walks the values LivenessBlockInfo::currentlyLiveValues reports at every
/// operation nested under `root` that has liveness information, restricted to
/// the values `partitionOf` tracks (a partition number; std::nullopt is not
/// tracked). `onOperation`, when set, gets each operation with its tracked
/// live values ordered by `before`. `onPair` gets every pair of distinct
/// tracked values of one partition that are live at once at some operation,
/// at least once and in no particular order.
///
/// Each block is swept once over the live ranges currentlyLiveValues uses
/// instead of asking for the live values of every operation, which is
/// quadratic in the length of the block. A pair a block receives as two
/// live-in values is reported by the block's predecessor nearer to the region
/// entry instead, where both are live out together, and a block nothing
/// reaches (as the resume block of a coroutine) skips the pairs of the
/// live-in values the last such block already paired, so values live across
/// many blocks are paired about once rather than once per block.
void forEachSimultaneouslyLive(
    mlir::Operation *root, const mlir::Liveness &liveness,
    llvm::function_ref<std::optional<unsigned>(mlir::Value)> partitionOf,
    llvm::function_ref<bool(mlir::Value, mlir::Value)> before,
    llvm::function_ref<void(mlir::Value, mlir::Value)> onPair,
    llvm::function_ref<void(mlir::Operation *, llvm::ArrayRef<mlir::Value>)>
        onOperation = nullptr);

mlir::FailureOr<HostStorageInterference> analyzeHostStorageInterference(
    mlir::ModuleOp module, llvm::ArrayRef<mlir::func::FuncOp> functions,
    llvm::function_ref<mlir::FailureOr<std::string>(mlir::Type)>
        physicalStorageKey,
    const llvm::DenseSet<mlir::Operation *> &materializedConstants,
    bool includeNestedRegions = false);

} // namespace vrc

#endif // VRC_ANALYSIS_HOSTSTORAGELIVENESS_H
