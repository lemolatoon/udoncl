#ifndef VRC_TARGET_HLSL_EMITTER_H
#define VRC_TARGET_HLSL_EMITTER_H
#include "VRC/Dialect/VRCGPU/VRCGPUDialect.h"
#include "llvm/Support/raw_ostream.h"
namespace vrc {
enum class HLSLLoopPolicy { Optimize, LimitExpansion };

mlir::LogicalResult emitGatherFragmentHLSL(::vrc::vrcgpu::KernelOp kernel,
                                           llvm::raw_ostream &out,
                                           HLSLLoopPolicy policy);
/// A gather kernel whose buffers hold several words per texel: each fragment
/// computes the words of one output texel together.
mlir::LogicalResult emitWordTexelFragmentHLSL(::vrc::vrcgpu::KernelOp kernel,
                                              llvm::raw_ostream &out,
                                              HLSLLoopPolicy policy);
mlir::LogicalResult
emitFragmentHLSL(::vrc::vrcgpu::KernelOp kernel, llvm::raw_ostream &out,
                 HLSLLoopPolicy policy = HLSLLoopPolicy::Optimize);
mlir::LogicalResult emitShaderLab(::vrc::vrcgpu::KernelOp kernel,
                                  llvm::raw_ostream &out);
} // namespace vrc
#endif
