#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/ArrayRef.h"
#include <cstdint>

#include "VRC/Dialect/Artifact/ArtifactDialect.h.inc"
#include "VRC/Dialect/Artifact/ArtifactEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "VRC/Dialect/Artifact/ArtifactAttrs.h.inc"
#define GET_OP_CLASSES
#include "VRC/Dialect/Artifact/ArtifactOps.h.inc"

namespace vrc::artifact {

/// Add a placement for the selected static tensors in a finalized package.
/// IDs are ordered by tensor ID. The capacity counts stored bytes including
/// texture padding, and a tensor can span multiple shards.
mlir::LogicalResult planStaticDataPlacement(PackageOp package,
                                            llvm::ArrayRef<int64_t> tensorIds,
                                            uint64_t maxShardBytes);

} // namespace vrc::artifact
