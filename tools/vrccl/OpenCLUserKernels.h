#ifndef UDONCL_TOOLS_VRCCL_OPENCLUSERKERNELS_H
#define UDONCL_TOOLS_VRCCL_OPENCLUSERKERNELS_H

#include "HostAnnotations.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include <cstdint>
#include <map>
#include <set>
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
  struct ScalarBound {
    unsigned argument;
    int32_t minimum;
    int32_t maximum;
  };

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
  /// Minimum buffer sizes in bytes for kernels proved from MLIR bodies.
  std::vector<int64_t> bufferBytes;
  std::vector<ScalarBound> scalarBounds;
  /// Empty for the standard sole output in the last buffer argument.
  std::vector<unsigned> outputs;
  bool inPlace = false;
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

/// A logical launch composed of physically single-output shaders.
struct NamedUserDeviceRecipe {
  struct Part {
    mlir::gpu::GPUFuncOp kernel;
    mlir::DenseI32ArrayAttr arguments;
    unsigned output;
  };
  mlir::FunctionType signature;
  std::vector<Part> parts;
  std::vector<mlir::Attribute> scratchShapes;
};

/// Owns the parsed Device libraries and indexes their verified kernels by the
/// literal name Host C uses in clCreateKernel.
struct NamedUserDeviceLibraries {
  std::vector<mlir::OwningOpRef<mlir::ModuleOp>> modules;
  std::map<std::string, mlir::gpu::GPUFuncOp, std::less<>> kernels;
  std::map<std::string, NamedUserDeviceRecipe, std::less<>> recipes;
  std::set<std::string, std::less<>> privateParts;
};

mlir::FailureOr<NamedUserDeviceLibraries>
loadNamedUserDeviceLibraries(llvm::ArrayRef<std::string> paths,
                             mlir::MLIRContext &context);

/// The public type omits the separate destination texture of an in-place
/// shader.
mlir::FunctionType namedOpenCLSignature(mlir::gpu::GPUFuncOp kernel);

/// Instantiates the verified GPU module with its assigned registry ID.
mlir::OwningOpRef<mlir::gpu::GPUModuleOp>
cloneNamedUserDeviceKernel(mlir::gpu::GPUFuncOp kernel, int32_t id);

std::set<std::string> collectOpenCLUserKernelNames(const llvm::Module &host);

/// Adds kernel names from linked LLVM-dialect Host launchers.
void collectOpenCLUserKernelNames(mlir::ModuleOp host,
                                  std::set<std::string> &created);

/// Matches the names the Host C creates against all Device definitions.
/// Fails, naming the kernel, when its arguments are not global buffers
/// followed by int, uint or float scalars.
mlir::FailureOr<OpenCLUserKernelSet>
discoverOpenCLUserKernels(const std::set<std::string> &created,
                          const llvm::Module *device,
                          const NamedUserDeviceLibraries &namedDevices,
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
                             const NamedUserDeviceLibraries &namedDevices,
                             llvm::raw_ostream &diagnostics);

} // namespace udoncl

#endif
