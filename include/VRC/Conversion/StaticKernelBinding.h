#ifndef VRC_CONVERSION_STATIC_KERNEL_BINDING_H
#define VRC_CONVERSION_STATIC_KERNEL_BINDING_H

#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/IR/Builders.h"

namespace vrc {

mlir::DictionaryAttr describeAssignedDispatchResource(mlir::Builder &builder,
                                                      int32_t operandIndex,
                                                      mlir::StringAttr access,
                                                      mlir::IntegerAttr id);

void setTypedDispatchBindingSnapshot(::vrc::vrc::DispatchOp dispatch,
                                     llvm::ArrayRef<mlir::Attribute> resources,
                                     mlir::ValueRange scalars,
                                     mlir::Builder &builder);

} // namespace vrc

#endif
