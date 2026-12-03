#include "OpenCLUserKernels.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <set>

using namespace mlir;

namespace udoncl {
namespace {

constexpr llvm::StringLiteral dispatchPrefix = "__vrc_opencl_dispatch_user_";
constexpr llvm::StringLiteral enqueuePrefix = "__vrc_enqueue_user_";

/// The kernels OpenCLAOT.c resolves by name or dispatches through a library
/// intrinsic (`udoncl_kernel_id`, LowerOpenCLAOTIntrinsics), whatever library
/// a runtime build enables: a Host that creates one keeps today's behavior.
bool isLibraryKernel(llvm::StringRef name) {
  static const std::set<std::string> names = {
      "udonblas_sgemm",
      "udonblas_sgemv",
      "udonblas_saxpy",
      "udonblas_sdot_product",
      "udonblas_sdot_reduce",
      "udonblas_arena_sgemm",
      "udonblas_arena_sgemm_strided_batched",
      "udonblas_arena_sgemm_strided_batched_large",
      "udonblas_arena_sgemm_strided_batched_wide",
      "udonblas_arena_sgemm_strided_batched_deep",
      "udondnn_convolution_forward",
      "udondnn_activation_forward",
      "udondnn_pooling_forward",
      "udondnn_softmax_forward",
      "udondnn_batchnorm_inference",
      "udondnn_op_tensor",
      "udondnn_large_pooling_forward",
      "udondnn_large_convolution_forward",
      "udondnn_large_activation_forward",
      "udondnn_large_op_tensor",
      "udondnn_arena_softmax_forward",
      "udonaten_rms_norm_small",
      "udonaten_embedding",
      "udonaten_tile",
      "udonaten_rms_norm_reduce",
      "udonaten_rms_norm_finalize",
      "udonaten_arena_pointwise",
      "udonaten_arena_tile",
      "udonaten_arena_rms_norm_reduce",
      "udonaten_arena_rms_norm_finalize",
      "udonaten_argmax_reduce",
      "udonaten_argmax_finalize",
      "udonaten_normal",
      "udononnx_matmul_nbits",
      "udononnx_matmul_nbits_q4",
      "udononnx_matmul_nbits_q4_zero_points",
      "udononnx_gather_copy",
      "udononnx_unary_f32",
      "udononnx_transpose_f32",
      "udononnx_slice_f32",
      "udononnx_expand_f32",
      "udononnx_concat2_f32",
      "udononnx_gather_axis0_f32",
      "udononnx_gather_block_quantized_q4",
      "udononnx_cast_i64_f32",
      "udononnx_equal_f32",
      "udononnx_where_f32",
      "udononnx_scatter_nd_f32",
  };
  return names.count(name.str()) != 0;
}

const llvm::Function *calledFunction(const llvm::CallBase *call) {
  return dyn_cast_or_null<llvm::Function>(
      call->getCalledOperand()->stripPointerCasts());
}

bool calls(const llvm::CallBase *call, llvm::StringRef name) {
  const llvm::Function *callee = calledFunction(call);
  return callee && callee->getName() == name;
}

std::optional<std::string> constantString(const llvm::Value *value) {
  auto *global = dyn_cast<llvm::GlobalVariable>(value->stripPointerCasts());
  if (!global || !global->hasInitializer() || !global->isConstant())
    return std::nullopt;
  auto *data = dyn_cast<llvm::ConstantDataSequential>(global->getInitializer());
  if (!data || !data->isCString())
    return std::nullopt;
  return data->getAsCString().str();
}

struct ParsedDispatch {
  int32_t id;
  unsigned bufferCount;
  std::string kernel;
};

std::optional<ParsedDispatch> parseDispatchName(llvm::StringRef name) {
  if (!name.consume_front(dispatchPrefix))
    return std::nullopt;
  auto [id, rest] = name.split('_');
  auto [buffers, kernel] = rest.split('_');
  ParsedDispatch parsed;
  if (id.getAsInteger(10, parsed.id) ||
      buffers.getAsInteger(10, parsed.bufferCount) || kernel.empty())
    return std::nullopt;
  parsed.kernel = kernel.str();
  return parsed;
}

/// The element type UDONCL_PUBLIC names for a kernel_arg_base_type pointer
/// such as "float*", or empty.
std::string bufferElementType(llvm::StringRef baseType) {
  baseType = baseType.trim();
  if (!baseType.consume_back("*"))
    return "";
  baseType = baseType.trim();
  if (baseType == "float")
    return "float32";
  if (baseType == "int" || baseType == "uint")
    return "int32";
  if (baseType == "long" || baseType == "ulong")
    return "int64";
  return "";
}

std::string enqueueName(const OpenCLUserKernel &kernel) {
  return (enqueuePrefix + llvm::Twine(kernel.id) + "_" +
          llvm::Twine(kernel.bufferCount) + "_" + kernel.name)
      .str();
}

std::string dispatchName(const OpenCLUserKernel &kernel) {
  return (dispatchPrefix + llvm::Twine(kernel.id) + "_" +
          llvm::Twine(kernel.bufferCount) + "_" + kernel.name)
      .str();
}
} // namespace

FailureOr<OpenCLUserKernelSet>
discoverOpenCLUserKernels(const llvm::Module &host, const llvm::Module &device,
                          llvm::raw_ostream &diagnostics) {
  std::set<std::string> created;
  for (const llvm::Function &function : host)
    for (const llvm::BasicBlock &block : function)
      for (const llvm::Instruction &instruction : block)
        if (auto *call = dyn_cast<llvm::CallBase>(&instruction))
          if (calls(call, "clCreateKernel") && call->arg_size() >= 2)
            if (std::optional<std::string> name =
                    constantString(call->getArgOperand(1)))
              created.insert(*name);
  OpenCLUserKernelSet set;
  for (const llvm::Function &function : device)
    if (!function.isDeclaration() &&
        function.getCallingConv() == llvm::CallingConv::SPIR_KERNEL &&
        isLibraryKernel(function.getName()))
      set.libraryKernels.push_back(function.getName().str());
  std::vector<OpenCLUserKernel> &kernels = set.kernels;
  int32_t id = firstOpenCLUserKernelId;
  for (const std::string &name : created) {
    const llvm::Function *function = device.getFunction(name);
    if (isLibraryKernel(name) || !function || function->isDeclaration() ||
        function->getCallingConv() != llvm::CallingConv::SPIR_KERNEL)
      continue;
    OpenCLUserKernel kernel{name, id, 0, "", {}};
    auto *baseTypes = function->getMetadata("kernel_arg_base_type");
    bool scalars = false;
    for (const llvm::Argument &argument : function->args()) {
      llvm::Type *type = argument.getType();
      if (type->isPointerTy() && !scalars) {
        ++kernel.bufferCount;
        auto *baseType =
            baseTypes && argument.getArgNo() < baseTypes->getNumOperands()
                ? dyn_cast<llvm::MDString>(
                      baseTypes->getOperand(argument.getArgNo()))
                : nullptr;
        kernel.bufferElementTypes.push_back(
            baseType ? bufferElementType(baseType->getString()) : "");
      } else if (type->isFloatTy()) {
        scalars = true;
        kernel.scalarKinds.push_back('f');
      } else if (type->isIntegerTy(32)) {
        scalars = true;
        kernel.scalarKinds.push_back('i');
      } else {
        diagnostics << "OpenCL kernel " << name << " argument "
                    << argument.getArgNo()
                    << " cannot be dispatched on Udon: a kernel takes its "
                       "__global buffers (inputs, then the output) followed "
                       "by int, uint or float scalars\n";
        return failure();
      }
    }
    if (kernel.bufferCount == 0 ||
        function->arg_size() > 32 /* UDONCL_AOT_KERNEL_CAPACITY */) {
      diagnostics << "OpenCL kernel " << name
                  << " cannot be dispatched on Udon: it needs an output "
                     "__global buffer and at most 32 arguments\n";
      return failure();
    }
    if (id > lastOpenCLUserKernelId) {
      diagnostics << "too many OpenCL user kernels; at most "
                  << lastOpenCLUserKernelId - firstOpenCLUserKernelId + 1
                  << " are supported\n";
      return failure();
    }
    kernels.push_back(std::move(kernel));
    ++id;
  }
  return set;
}

LogicalResult writeOpenCLUserKernelHeaders(const OpenCLUserKernelSet &set,
                                           llvm::StringRef directory,
                                           llvm::raw_ostream &diagnostics) {
  ArrayRef<OpenCLUserKernel> kernels = set.kernels;
  ArrayRef<std::string> libraryKernels = set.libraryKernels;
  if (std::error_code error = llvm::sys::fs::create_directories(directory)) {
    diagnostics << "cannot create " << directory << ": " << error.message()
                << "\n";
    return failure();
  }
  llvm::SmallString<256> dispatchPath(directory);
  llvm::sys::path::append(dispatchPath, "udoncl_aot_user_dispatch.h");
  llvm::sys::path::native(dispatchPath, llvm::sys::path::Style::posix);
  std::string declarations, dispatch;
  {
    llvm::raw_string_ostream out(declarations);
    out << "/* Generated by udonclc --emit-opencl-user-kernels; do not edit. "
           "*/\n";
    if (!kernels.empty()) {
      // clEnqueueNDRangeKernel now launches kernels of the Host's own, so it
      // stays reachable: compile the dispatch paths of only the UdonCL
      // libraries whose kernels the Device libraries define.
      for (const auto &[macro, prefixes] :
           {std::pair<const char *, std::vector<llvm::StringRef>>{
                "UDONCL_AOT_ENABLE_BLAS", {"udonblas_"}},
            {"UDONCL_AOT_ENABLE_DNN", {"udondnn_", "udonaten_"}},
            {"UDONCL_AOT_ENABLE_ONNX", {"udononnx_"}}})
        if (llvm::none_of(libraryKernels, [&](const std::string &name) {
              return llvm::any_of(prefixes, [&](llvm::StringRef prefix) {
                return llvm::StringRef(name).starts_with(prefix);
              });
            }))
          out << "#undef " << macro << "\n#define " << macro << " 0\n";
      out << "#define UDONCL_AOT_USER_KERNEL_COUNT " << kernels.size() << "\n";
      out << "#define UDONCL_AOT_USER_KERNEL_DISPATCH \"";
      llvm::printEscapedString(dispatchPath, out);
      out << "\"\n";
    }
  }
  {
    llvm::raw_string_ostream out(dispatch);
    out << "/* Generated by udonclc --emit-opencl-user-kernels; do not edit. "
           "*/\n";
    for (const OpenCLUserKernel &kernel : kernels) {
      out << "extern cl_int " << dispatchName(kernel) << "(";
      for (unsigned index = 0; index < kernel.bufferCount; ++index)
        out << (index ? ", " : "") << "cl_uint";
      for (char kind : kernel.scalarKinds)
        out << ", " << (kind == 'f' ? "cl_float" : "cl_int");
      out << ");\n";
    }
    out << "\nstatic cl_uint udoncl_user_kernel_id(const char *name) {\n";
    for (const OpenCLUserKernel &kernel : kernels)
      out << "  if (udoncl_string_equal(name, \"" << kernel.name
          << "\"))\n    return " << kernel.id << ";\n";
    out << "  return 0;\n}\n\n";
    // One enqueue entry point per kernel, like the library
    // `__vrc_enqueue_*_device_args` functions: the compiler binds every
    // clEnqueueNDRangeKernel of the kernel to it with the values its
    // clSetKernelArg calls set (bindOpenCLUserKernelLaunches).
    for (const OpenCLUserKernel &kernel : kernels) {
      out << "cl_int " << enqueueName(kernel) << "(cl_command_queue queue";
      for (unsigned index = 0; index < kernel.bufferCount; ++index)
        out << ", cl_mem buffer" << index;
      unsigned argument = kernel.bufferCount;
      for (char kind : kernel.scalarKinds)
        out << ", " << (kind == 'f' ? "cl_float" : "cl_int") << " scalar"
            << argument++;
      out << ", cl_uint wait_count, const cl_event *wait_list, cl_event "
             "*event) {\n";
      out << "  cl_int pending;\n";
      out << "  if (queue != &udoncl_queue || !queue->active";
      for (unsigned index = 0; index < kernel.bufferCount; ++index)
        out << " ||\n      !buffer" << index
            << " || !udoncl_mem_is_active(buffer" << index
            << ") ||\n      udoncl_mem_context(buffer" << index
            << ") != queue->context";
      out << " ||\n      udoncl_wait_list(queue, wait_count, wait_list) != "
             "CL_SUCCESS)\n    return CL_INVALID_VALUE;\n";
      if (kernel.bufferCount == 1) {
        out << "  if (udoncl_prepare_resources(buffer0, 0, 0) != CL_SUCCESS)\n"
               "    return CL_OUT_OF_RESOURCES;\n";
      } else {
        out << "  UDONCL_RETURN_IF_READ_WRITE_ALIAS(buffer"
            << kernel.bufferCount - 1;
        for (unsigned index = 0; index + 1 < kernel.bufferCount; ++index)
          out << ", buffer" << index;
        out << ");\n";
      }
      out << "  pending = " << dispatchName(kernel) << "(";
      for (unsigned index = 0; index < kernel.bufferCount; ++index)
        out << (index ? ", " : "") << "udoncl_mem_physical_token(buffer"
            << index << ")";
      for (unsigned index = kernel.bufferCount; index < argument; ++index)
        out << ", scalar" << index;
      out << ");\n  return udoncl_finish_enqueue(queue, "
             "CL_COMMAND_NDRANGE_KERNEL, pending,\n"
             "                               CL_FALSE, event);\n}\n\n";
    }
  }
  for (auto [name, text] : {std::pair<const char *, std::string *>{
                                "udoncl_aot_user_kernels.h", &declarations},
                            {"udoncl_aot_user_dispatch.h", &dispatch}}) {
    llvm::SmallString<256> path(directory);
    llvm::sys::path::append(path, name);
    std::error_code error;
    llvm::raw_fd_ostream file(path, error, llvm::sys::fs::OF_None);
    if (error) {
      diagnostics << "cannot write " << path << ": " << error.message() << "\n";
      return failure();
    }
    file << *text;
  }
  return success();
}

DictionaryAttr describeOpenCLUserKernels(MLIRContext *context,
                                         ArrayRef<OpenCLUserKernel> kernels,
                                         ArrayRef<PublicGlobal> publicGlobals) {
  Builder builder(context);
  SmallVector<Attribute> entries, publics;
  for (const OpenCLUserKernel &kernel : kernels) {
    SmallVector<Attribute> types;
    for (const std::string &type : kernel.bufferElementTypes)
      types.push_back(builder.getStringAttr(type));
    entries.push_back(builder.getDictionaryAttr({
        builder.getNamedAttr("buffer_count",
                             builder.getI32IntegerAttr(kernel.bufferCount)),
        builder.getNamedAttr("buffer_element_types",
                             builder.getArrayAttr(types)),
        builder.getNamedAttr("id", builder.getI32IntegerAttr(kernel.id)),
        builder.getNamedAttr("name", builder.getStringAttr(kernel.name)),
        builder.getNamedAttr("scalar_kinds",
                             builder.getStringAttr(kernel.scalarKinds)),
    }));
  }
  for (const PublicGlobal &global : publicGlobals)
    publics.push_back(builder.getDictionaryAttr({
        builder.getNamedAttr("element_type",
                             builder.getStringAttr(global.elementType)),
        builder.getNamedAttr("symbol", builder.getStringAttr(global.symbol)),
    }));
  return builder.getDictionaryAttr({
      builder.getNamedAttr("kernels", builder.getArrayAttr(entries)),
      builder.getNamedAttr("public_globals", builder.getArrayAttr(publics)),
  });
}

FailureOr<std::map<int64_t, std::string>>
describeOpenCLUserDispatches(ModuleOp host, DictionaryAttr launchSizes,
                             llvm::raw_ostream &diagnostics) {
  std::map<int64_t, std::string> names;
  SmallVector<std::pair<func::FuncOp, ParsedDispatch>> declarations;
  for (func::FuncOp function : host.getOps<func::FuncOp>())
    if (std::optional<ParsedDispatch> parsed =
            parseDispatchName(function.getSymName()))
      declarations.push_back({function, *parsed});
  if (declarations.empty())
    return names;

  // The global work size every clEnqueueNDRangeKernel of the Host C passes,
  // by kernel, and why a kernel's size cannot be proven.
  std::map<std::string, std::vector<int64_t>> globalSizes;
  std::map<std::string, std::string> unresolved;
  std::string unresolvedKernel;
  if (launchSizes) {
    auto sizes = launchSizes.getAs<DictionaryAttr>("global_sizes");
    auto reasons = launchSizes.getAs<DictionaryAttr>("unresolved");
    if (!sizes || !reasons) {
      diagnostics << "invalid OpenCL user kernel launch sizes\n";
      return failure();
    }
    for (NamedAttribute entry : sizes) {
      auto extents = dyn_cast<DenseI64ArrayAttr>(entry.getValue());
      if (!extents) {
        diagnostics << "invalid OpenCL user kernel launch sizes\n";
        return failure();
      }
      globalSizes[entry.getName().str()] = std::vector<int64_t>(
          extents.asArrayRef().begin(), extents.asArrayRef().end());
    }
    for (NamedAttribute entry : reasons)
      if (auto reason = dyn_cast<StringAttr>(entry.getValue()))
        unresolved[entry.getName().str()] = reason.str();
    if (auto function = launchSizes.getAs<StringAttr>("unresolved_function"))
      unresolvedKernel = function.str();
  }

  Builder builder(host.getContext());
  for (auto &[function, parsed] : declarations) {
    names[parsed.id] = parsed.kernel;
    std::optional<std::vector<int64_t>> global;
    {
      auto reason = unresolved.find(parsed.kernel);
      auto found = globalSizes.find(parsed.kernel);
      if (reason != unresolved.end() || found == globalSizes.end()) {
        diagnostics << "cannot derive the NDRange of OpenCL kernel "
                    << parsed.kernel << ": "
                    << (reason != unresolved.end()
                            ? reason->second
                            : "no clEnqueueNDRangeKernel of the Host C "
                              "provably launches it" +
                                  (unresolvedKernel.empty()
                                       ? std::string()
                                       : " (the kernel launched in " +
                                             unresolvedKernel +
                                             " is not a known clCreateKernel "
                                             "result)"))
                    << "; launch it with a constant work dimension and "
                       "global work size\n";
        return failure();
      }
      global = found->second;
    }
    if (global->size() != 3 || llvm::any_of(*global, [](int64_t extent) {
          return extent < 1 || extent > 8192;
        })) {
      diagnostics << "OpenCL kernel " << parsed.kernel
                  << " needs a global work size of one to three extents of 1 "
                     "to 8192\n";
      return failure();
    }
    SmallVector<int32_t> extents(global->begin(), global->end());
    function->setAttr(
        "vrc.device_dispatch",
        builder.getDictionaryAttr(
            {builder.getNamedAttr("kernel_id",
                                  builder.getI32IntegerAttr(parsed.id)),
             builder.getNamedAttr(
                 "buffer_count", builder.getI32IntegerAttr(parsed.bufferCount)),
             builder.getNamedAttr("global_size",
                                  builder.getDenseI32ArrayAttr(extents))}));
  }
  return names;
}

} // namespace udoncl
