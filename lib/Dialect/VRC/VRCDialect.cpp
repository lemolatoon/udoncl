#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Transforms/InliningUtils.h"
#include "llvm/ADT/TypeSwitch.h"
#define GET_TYPEDEF_CLASSES
#include "VRC/Dialect/VRC/VRCDialect.cpp.inc"
#include "VRC/Dialect/VRC/VRCTypes.cpp.inc"
namespace {
struct VRCInlinerInterface final : mlir::DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;
  bool isLegalToInline(mlir::Operation *, mlir::Region *, bool,
                       mlir::IRMapping &) const override {
    return true;
  }
};
} // namespace
void vrc::vrc::VRCDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "VRC/Dialect/VRC/VRCTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "VRC/Dialect/VRC/VRCOps.cpp.inc"
      >();
  addInterfaces<VRCInlinerInterface>();
}
#define GET_OP_CLASSES
#include "VRC/Dialect/VRC/VRCOps.cpp.inc"

namespace {
mlir::LogicalResult verifyHostRuntimeOperation(mlir::Operation *operation) {
  mlir::Operation *function =
      operation->getParentOfType<mlir::func::FuncOp>().getOperation();
  if (!function)
    function = operation->getParentOfType<mlir::async::FuncOp>().getOperation();
  if (!function || !mlir::isa<mlir::ModuleOp>(function->getParentOp()))
    return operation->emitOpError("must belong to the Host runtime path");
  return mlir::success();
}

std::optional<int64_t> constantI32(mlir::Value value) {
  auto constant = value.getDefiningOp<mlir::arith::ConstantIntOp>();
  if (!constant || !constant.getType().isInteger(32))
    return std::nullopt;
  return constant.value();
}
} // namespace

mlir::LogicalResult vrc::vrc::BufferAllocOp::verify() {
  if (mlir::failed(verifyHostRuntimeOperation(*this)))
    return mlir::failure();
  if (getFormat() != "rgba8_unorm")
    return emitOpError("initial Device buffers require rgba8_unorm format");
  if (getUsage() != "storage")
    return emitOpError("initial Device buffers require storage usage");
  if (auto id = constantI32(getLogicalId()); id && *id <= 0)
    return emitOpError("constant logical id must be positive");
  if (auto size = constantI32(getByteSize()); size && *size <= 0)
    return emitOpError("constant byte size must be positive");
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::StaticBufferOp::verify() {
  if (getResourceId() < 0)
    return emitOpError("resource id must be nonnegative");
  if (getByteSize() <= 0)
    return emitOpError("byte size must be positive");
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::AssignedBufferOp::verify() {
  if (getResourceId() < 0)
    return emitOpError("resource id must be nonnegative");
  if (getTextureId() <= 0)
    return emitOpError("texture id must be positive");
  if (getCapacityBytes() <= 0)
    return emitOpError("capacity must be positive");
  if (getFormat() != "rgba8_unorm")
    return emitOpError("initial assigned buffers require rgba8_unorm format");
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::BufferReleaseOp::verify() {
  return verifyHostRuntimeOperation(*this);
}

mlir::LogicalResult vrc::vrc::BufferUploadOp::verify() {
  if (mlir::failed(verifyHostRuntimeOperation(*this)))
    return mlir::failure();
  if (auto offset = constantI32(getDestinationOffset()); offset && *offset < 0)
    return emitOpError("constant destination offset must be non-negative");
  if (auto size = constantI32(getByteSize()); size && *size <= 0)
    return emitOpError("constant byte size must be positive");
  if (auto pointer = constantI32(getHostPointer()); pointer && *pointer == 0)
    return emitOpError("constant Host pointer must be non-null");
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::BufferReadbackOp::verify() {
  if (mlir::failed(verifyHostRuntimeOperation(*this)))
    return mlir::failure();
  if (auto offset = constantI32(getSourceOffset()); offset && *offset < 0)
    return emitOpError("constant source offset must be non-negative");
  if (auto size = constantI32(getByteSize()); size && *size <= 0)
    return emitOpError("constant byte size must be positive");
  if (auto pointer = constantI32(getHostPointer()); pointer && *pointer == 0)
    return emitOpError("constant Host pointer must be non-null");
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::BufferCopyOp::verify() {
  if (mlir::failed(verifyHostRuntimeOperation(*this)))
    return mlir::failure();
  for (auto [name, value] :
       {std::pair{"source offset", getSourceOffset()},
        std::pair{"destination offset", getDestinationOffset()}})
    if (auto constant = constantI32(value); constant && *constant < 0)
      return emitOpError() << "constant " << name << " must be non-negative";
  if (auto size = constantI32(getByteSize()); size && *size <= 0)
    return emitOpError("constant byte size must be positive");
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::BufferFillOp::verify() {
  if (mlir::failed(verifyHostRuntimeOperation(*this)))
    return mlir::failure();
  auto offset = constantI32(getDestinationOffset());
  auto size = constantI32(getByteSize());
  auto pointer = constantI32(getHostPointer());
  auto pattern = constantI32(getPatternSize());
  if (offset && (*offset < 0 || *offset % 4))
    return emitOpError(
        "constant destination offset must be a non-negative multiple of 4");
  if (size && (*size <= 0 || *size % 4))
    return emitOpError("constant byte size must be a positive multiple of 4");
  if (pointer && (*pointer == 0 || *pointer % 4))
    return emitOpError(
        "constant Host pointer must be a non-null multiple of 4");
  if (pattern && (*pattern < 4 || *pattern > 128 || *pattern % 4))
    return emitOpError(
        "constant pattern size must be a multiple of 4 in [4, 128]");
  if (size && pattern && *size % *pattern)
    return emitOpError("constant byte size must repeat the pattern exactly");
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::DispatchDescCreateOp::verify() {
  if (mlir::failed(verifyHostRuntimeOperation(*this)))
    return mlir::failure();
  if (getKernelIdAttr().getInt() <= 0)
    return emitOpError("requires a positive kernel id");
  if (getScalarKinds().size() != getScalars().size())
    return emitOpError("scalar kind count must match captured values");
  for (auto [kindValue, scalar] : llvm::zip(getScalarKinds(), getScalars())) {
    auto kind = mlir::dyn_cast<mlir::StringAttr>(kindValue);
    if (!kind || (kind != "f32" && kind != "i32"))
      return emitOpError("supports only f32 and i32 scalar kinds");
    if ((kind == "f32" && !scalar.getType().isF32()) ||
        (kind == "i32" && !scalar.getType().isInteger(32)))
      return emitOpError("captured scalar type does not match its kind");
  }
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::DispatchOp::verify() {
  if (mlir::failed(verifyHostRuntimeOperation(*this)))
    return mlir::failure();
  if (getKernelIdAttr().getInt() <= 0)
    return emitOpError("requires a positive kernel id");
  if (auto descriptor =
          getDesc().getDefiningOp<::vrc::vrc::DispatchDescCreateOp>())
    if (descriptor.getKernelId() != getKernelId())
      return emitOpError("descriptor kernel id must match dispatch kernel id");
  unsigned buffers = 0;
  for (auto value : getArgumentKinds()) {
    auto kind = mlir::dyn_cast<mlir::StringAttr>(value);
    if (!kind || (kind != "buffer" && kind != "f32" && kind != "i32"))
      return emitOpError("unsupported descriptor argument kind");
    buffers += kind == "buffer";
  }
  if (buffers != getResources().size())
    return emitOpError("ordered resource count must match buffer arguments");
  if (getResourceAccesses().size() != getResources().size())
    return emitOpError("resource access count must match ordered resources");
  auto positions = getStaticResourcePositions();
  if (getStaticResourceIndices().empty() != !positions)
    return emitOpError(
        "static resource positions and index operands must appear together");
  if (positions) {
    if (positions->size() != getStaticResourceIndices().size())
      return emitOpError(
          "static resource position count must match index operands");
    int32_t previous = -1;
    for (int32_t position : *positions) {
      if (position < 0 ||
          static_cast<size_t>(position) >= getResources().size())
        return emitOpError("static resource position is out of range");
      if (position <= previous)
        return emitOpError(
            "static resource positions must be sorted and unique");
      previous = position;
    }
  }
  std::optional<size_t> output;
  for (auto [index, value] : llvm::enumerate(getResourceAccesses())) {
    auto access = mlir::dyn_cast<mlir::StringAttr>(value);
    if (!access || (access != "read" && access != "write"))
      return emitOpError("resource access must be read or write");
    if (access == "write") {
      if (output)
        return emitOpError("VRC fragment dispatch requires one write resource");
      output = index;
    }
  }
  if (!output)
    return emitOpError("VRC fragment dispatch requires one write resource");
  auto staging = (*this)->getAttr("vrc.opencl_in_place");
  if (staging && (!mlir::isa<mlir::UnitAttr>(staging) ||
                  getResources().size() != 2 || *output != 1 || positions))
    return emitOpError(
        "in-place staging requires exactly two ordered resource roles");
  for (auto [index, resource] : llvm::enumerate(getResources()))
    if (!staging && index != *output && resource == getResources()[*output])
      return emitOpError() << "resource " << index
                           << " reads the same SSA value written by "
                           << "resource " << *output;
  auto global = getGlobalSize(), local = getLocalSize(),
       offset = getGlobalOffset();
  if (global.size() != 3 || local.size() != 3 || offset.size() != 3)
    return emitOpError("NDRange must contain three dimensions");
  for (unsigned i = 0; i < 3; ++i)
    if (global[i] <= 0 || local[i] <= 0 || offset[i] < 0 ||
        global[i] % local[i] || int64_t(global[i]) + offset[i] > INT32_MAX)
      return emitOpError("invalid size, offset or local-size divisibility");
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::AwaitOp::verify() {
  if (mlir::failed(verifyHostRuntimeOperation(*this)))
    return mlir::failure();
  auto function = (*this)->getParentOfType<mlir::func::FuncOp>();
  auto effect =
      function ? function->getAttrOfType<mlir::StringAttr>("vrc.async_effect")
               : mlir::StringAttr();
  if (!effect || effect.getValue() != "may_suspend")
    return emitOpError("requires a may_suspend Host function");
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::EventAsAsyncOp::verify() {
  if (mlir::failed(verifyHostRuntimeOperation(*this)))
    return mlir::failure();
  auto value = mlir::dyn_cast<mlir::async::ValueType>(getValue().getType());
  if (!value || !value.getValueType().isInteger(32))
    return emitOpError("must produce !async.value<i32>");
  return mlir::success();
}

mlir::LogicalResult vrc::vrc::EventStatusOp::verify() {
  return verifyHostRuntimeOperation(*this);
}
