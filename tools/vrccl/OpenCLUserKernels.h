#ifndef UDONCL_TOOLS_VRCCL_OPENCLUSERKERNELS_H
#define UDONCL_TOOLS_VRCCL_OPENCLUSERKERNELS_H

#include "HostAnnotations.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace llvm {
class Module;
class raw_ostream;
} // namespace llvm

namespace udoncl {

/// An OpenCL C kernel of the Device libraries that the Host C creates by name
/// (`clCreateKernel`) and that no UdonCL library kernel of the OpenCL AOT
/// runtime provides. The linked runtime dispatches it through the intrinsic
/// `__vrc_opencl_dispatch_user_<id>_<bufferCount>_<name>`, whose operands are
/// the physical tokens of its buffer arguments followed by its scalars.
struct OpenCLUserKernel {
  std::string name;
  int32_t id;
  /// The leading global buffer arguments; the last one is written.
  unsigned bufferCount;
  /// 'i' (int or uint) or 'f' (float) for every scalar after the buffers.
  std::string scalarKinds;
  /// The element type of every buffer argument from its
  /// kernel_arg_base_type: "float32", "int32", "int64", or empty when the
  /// Device module does not name a type UDONCL_PUBLIC can declare.
  std::vector<std::string> bufferElementTypes;
};

/// User kernels take the ids from here up, in name order; library kernels
/// stay below and synthesized kernels start at 4096.
inline constexpr int32_t firstOpenCLUserKernelId = 1024;
inline constexpr int32_t lastOpenCLUserKernelId = 4095;

struct OpenCLUserKernelSet {
  std::vector<OpenCLUserKernel> kernels;
  /// The UdonCL library kernels the Device libraries define.
  std::vector<std::string> libraryKernels;
};

/// Finds the user kernels of `device` that `host` creates by a constant name.
/// Fails, naming the kernel, when its arguments are not global buffers
/// followed by int, uint or float scalars.
mlir::FailureOr<OpenCLUserKernelSet>
discoverOpenCLUserKernels(const llvm::Module &host, const llvm::Module &device,
                          llvm::raw_ostream &diagnostics);

/// Writes `udoncl_aot_user_kernels.h`, which OpenCLAOT.c is compiled with
/// (`-include`), and `udoncl_aot_user_dispatch.h`, which it includes when
/// there are user kernels, into `directory`. Without user kernels the first
/// header is empty and the runtime is unchanged; with them, it also leaves
/// out the dispatch paths of the UdonCL libraries the Device libraries do not
/// define a kernel of.
mlir::LogicalResult
writeOpenCLUserKernelHeaders(const OpenCLUserKernelSet &set,
                             llvm::StringRef directory,
                             llvm::raw_ostream &diagnostics);

/// The `udoncl.opencl_user_kernels` attribute with which
/// vrc-bind-opencl-user-kernel-launches binds every clEnqueueNDRangeKernel of
/// a user kernel in the imported Host C to its runtime entry point
/// `__vrc_enqueue_user_<id>_<bufferCount>_<name>` and checks the element
/// types of the UDONCL_PUBLIC variables it passes.
mlir::DictionaryAttr
describeOpenCLUserKernels(mlir::MLIRContext *context,
                          llvm::ArrayRef<OpenCLUserKernel> kernels,
                          llvm::ArrayRef<PublicGlobal> publicGlobals);

/// Describes every user kernel dispatch intrinsic of the linked Unity Host
/// `host` with `vrc.device_dispatch`, so LowerOpenCLAOTIntrinsics lowers it
/// like a library kernel. The NDRange is the constant global work size
/// every `clEnqueueNDRangeKernel` of the kernel in the Host C passes, as
/// vrc-bind-opencl-user-kernel-launches recorded it in `launchSizes`
/// (`udoncl.opencl_user_launch_sizes`; null without a Host C). Returns the
/// user kernel names by id.
mlir::FailureOr<std::map<int64_t, std::string>>
describeOpenCLUserDispatches(mlir::ModuleOp host,
                             mlir::DictionaryAttr launchSizes,
                             llvm::raw_ostream &diagnostics);

} // namespace udoncl

#endif
