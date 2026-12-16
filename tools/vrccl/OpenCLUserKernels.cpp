#include "OpenCLUserKernels.h"

#include "VRC/ABI/AsyncDeviceWork.h"
#include "VRC/Conversion/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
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

#include <limits>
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

bool isKernelIdentifier(StringRef name) {
  return !name.empty() &&
         (llvm::isAlpha(name.front()) || name.front() == '_') &&
         llvm::all_of(name, [](char character) {
           return llvm::isAlnum(character) || character == '_';
         });
}

LogicalResult loadRecipe(ModuleOp module, NamedUserDeviceLibraries &devices) {
  auto attribute = module->getAttr("vrc.opencl_entry");
  if (!attribute)
    return success();
  auto entry = dyn_cast<DictionaryAttr>(attribute);
  auto name = entry ? entry.getAs<StringAttr>("name") : nullptr;
  auto signature = entry ? entry.getAs<TypeAttr>("signature") : nullptr;
  auto type =
      signature ? dyn_cast<FunctionType>(signature.getValue()) : nullptr;
  auto parts = entry ? entry.getAs<ArrayAttr>("parts") : nullptr;
  if (!name || !isKernelIdentifier(name.getValue()) ||
      isLibraryKernel(name.getValue()) ||
      devices.kernels.count(name.getValue()) ||
      devices.recipes.count(name.getValue()) || !type || type.getNumResults() ||
      type.getNumInputs() > 16 || !parts || parts.size() < 2)
    return module.emitError("invalid named Device output recipe");

  NamedUserDeviceRecipe recipe{type, {}, {}};
  DenseI32ArrayAttr grid;
  std::set<int32_t> outputs;
  std::set<int32_t> inputs;
  for (Attribute raw : parts) {
    auto part = dyn_cast<DictionaryAttr>(raw);
    auto symbol = part ? part.getAs<FlatSymbolRefAttr>("kernel") : nullptr;
    auto arguments =
        part ? part.getAs<DenseI32ArrayAttr>("arguments") : nullptr;
    auto found = symbol ? devices.kernels.find(symbol.getValue())
                        : devices.kernels.end();
    if (found == devices.kernels.end() ||
        found->second->getParentOfType<ModuleOp>() != module || !arguments ||
        !devices.privateParts.insert(found->first).second)
      return module.emitError("invalid or duplicate named Device output part");
    auto kernel = found->second;
    auto partGrid = kernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size");
    if (!partGrid || (grid && grid != partGrid) ||
        kernel->hasAttr("vrc.output_granule") ||
        kernel->hasAttr("vrc.argument_bounds") ||
        arguments.size() != kernel.getNumArguments())
      return kernel.emitError(
          "output parts require a common full-write launch");
    grid = partGrid;
    auto types = kernel.getArgumentTypes();
    unsigned buffers = llvm::count_if(
        types, [](Type argument) { return isa<MemRefType>(argument); });
    if (buffers < 2)
      return kernel.emitError("output part requires an input buffer");
    std::set<int32_t> seen;
    for (auto [index, argument] : llvm::enumerate(arguments.asArrayRef())) {
      if (argument < 0 || argument >= type.getNumInputs() ||
          types[index] != type.getInput(argument) ||
          !seen.insert(argument).second)
        return kernel.emitError(
            "output part argument map disagrees with its types");
      if (index + 1 == buffers) {
        if (!outputs.insert(argument).second)
          return kernel.emitError("output part writes an earlier output");
      } else if (index < buffers) {
        inputs.insert(argument);
      }
    }
    unsigned output = arguments[buffers - 1];
    recipe.parts.push_back({kernel, arguments, output});
  }

  bool scalars = false;
  for (auto [argument, parameter] : llvm::enumerate(type.getInputs())) {
    if (auto buffer = dyn_cast<MemRefType>(parameter)) {
      bool read = inputs.count(argument), write = outputs.count(argument);
      if (scalars || read == write || !buffer.hasStaticShape() ||
          buffer.getRank() != 1)
        return module.emitError(
            "logical buffers must have unique read or write roles");
    } else {
      if (!parameter.isF32() && !parameter.isInteger(32))
        return module.emitError("output recipe scalar must be f32 or i32");
      scalars = true;
    }
  }
  devices.recipes.emplace(name.getValue().str(), std::move(recipe));
  return success();
}

LogicalResult loadReductionRecipe(ModuleOp module,
                                  NamedUserDeviceLibraries &devices) {
  auto raw = module->getAttr("vrc.opencl_reduction_entry");
  if (!raw)
    return success();
  auto entry = dyn_cast<DictionaryAttr>(raw);
  auto name = entry ? entry.getAs<StringAttr>("name") : nullptr;
  auto signature = entry ? entry.getAs<TypeAttr>("signature") : nullptr;
  auto type =
      signature ? dyn_cast<FunctionType>(signature.getValue()) : nullptr;
  if (!name || !isKernelIdentifier(name.getValue()) ||
      isLibraryKernel(name.getValue()) ||
      devices.kernels.count(name.getValue()) ||
      devices.recipes.count(name.getValue()) || !type || type.getNumResults() ||
      (type.getNumInputs() != 2 && type.getNumInputs() != 3) ||
      (type.getNumInputs() == 3 && !type.getInput(2).isInteger(32)))
    return module.emitError("invalid named Device reduction recipe");

  auto lookup = [&](FlatSymbolRefAttr symbol) -> gpu::GPUFuncOp {
    if (!symbol)
      return {};
    auto found = devices.kernels.find(symbol.getValue());
    if (found == devices.kernels.end() ||
        found->second->getParentOfType<ModuleOp>() != module ||
        devices.privateParts.count(found->first))
      return {};
    return found->second;
  };
  auto stages = entry.getAs<ArrayAttr>("partials");
  auto complete = lookup(entry.getAs<FlatSymbolRefAttr>("complete"));
  if (!stages || stages.empty() ||
      stages.size() >= ::vrc::kMaxOpenCLDispatchSequenceParts || !complete ||
      complete.getNumArguments() != stages.size() + 1 ||
      complete->hasAttr("vrc.output_granule") ||
      complete->hasAttr("vrc.argument_bounds"))
    return module.emitError("invalid named Device reduction stages");

  auto input = dyn_cast<MemRefType>(type.getInput(0));
  auto output = dyn_cast<MemRefType>(type.getInput(1));
  auto completeShape = complete.getKnownGridSizeAttr();
  if (!input || !input.getElementType().isF32() || !output ||
      !output.getElementType().isF32() ||
      complete.getArgument(stages.size()).getType() != output ||
      completeShape[1] != 1 || output.getNumElements() != completeShape[0] ||
      complete->getAttr("vrc.triton_program_grid") != completeShape)
    return module.emitError(
        "named Device reduction layout or signature mismatch");

  Builder builder(module.getContext());
  NamedUserDeviceRecipe recipe{type, {}, {}};
  SmallVector<int32_t> completionArguments;
  Attribute bounds;
  int64_t partials = 0;
  for (auto [bank, element] : llvm::enumerate(stages)) {
    auto partial = lookup(dyn_cast<FlatSymbolRefAttr>(element));
    if (!partial || partial == complete ||
        partial.getNumArguments() != type.getNumInputs() ||
        partial->hasAttr("vrc.output_granule") ||
        partial.getArgument(0).getType() != input ||
        (type.getNumInputs() == 3 &&
         partial.getArgument(2).getType() != type.getInput(2)) ||
        (bank && partial->getAttr("vrc.argument_bounds") != bounds))
      return module.emitError("invalid named Device reduction partial");
    bounds = partial->getAttr("vrc.argument_bounds");
    auto scratch = dyn_cast<MemRefType>(partial.getArgument(1).getType());
    auto shape = partial.getKnownGridSizeAttr();
    if (!scratch || !scratch.getElementType().isF32() ||
        complete.getArgument(bank).getType() != scratch ||
        shape[0] != completeShape[0] ||
        scratch.getNumElements() != int64_t{shape[0]} * shape[1])
      return module.emitError("named Device reduction scratch layout mismatch");
    int32_t scratchSlot = -1 - static_cast<int32_t>(bank);
    SmallVector<int32_t, 3> partialArguments{0, scratchSlot};
    if (type.getNumInputs() == 3)
      partialArguments.push_back(2);
    recipe.parts.push_back(
        {partial, builder.getDenseI32ArrayAttr(partialArguments), 1});
    recipe.scratchShapes.push_back(shape);
    completionArguments.push_back(scratchSlot);
    devices.privateParts.insert(partial.getName().str());
    partials += shape[1];
  }
  if (partials < 2)
    return module.emitError(
        "named Device reduction needs at least two partial sums");
  completionArguments.push_back(1);
  recipe.parts.push_back(
      {complete, builder.getDenseI32ArrayAttr(completionArguments), 1});
  devices.privateParts.insert(complete.getName().str());
  devices.recipes.try_emplace(name.getValue().str(), std::move(recipe));
  return success();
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

FailureOr<NamedUserDeviceLibraries>
loadNamedUserDeviceLibraries(ArrayRef<std::string> paths,
                             MLIRContext &context) {
  NamedUserDeviceLibraries result;
  for (const std::string &path : paths) {
    auto module = parseSourceFile<ModuleOp>(path, &context);
    if (!module || failed(verify(*module)))
      return failure();
    for (Operation &op : *module->getBody()) {
      auto gpuModule = dyn_cast<gpu::GPUModuleOp>(op);
      if (!gpuModule)
        return op.emitError("named Device MLIR must contain GPU modules");
      auto functions = gpuModule.getOps<gpu::GPUFuncOp>();
      if (!llvm::hasSingleElement(functions) ||
          !llvm::hasSingleElement(*gpuModule.getBody()))
        return gpuModule.emitError(
            "named Device GPU module must contain one kernel");
      gpu::GPUFuncOp kernel = *functions.begin();
      StringRef name = kernel.getName();
      if (!isKernelIdentifier(name))
        return kernel.emitError("named Device kernel needs a C identifier");
      if (isLibraryKernel(name))
        return kernel.emitError(
            "named Device kernel uses a reserved library name");
      if (!kernel->hasAttr("vrc.synthesized_kernel") ||
          kernel->hasAttr("vrc.gather_proven") ||
          kernel->hasAttr("vrc.kernel_id"))
        return kernel.emitError(
            "named Device kernel needs vrc.synthesized_kernel; "
            "proof and ID are assigned by the compiler");
      if (kernel->hasAttr("vrc.device_partition_texture_shape") ||
          kernel->hasAttr("vrc.device_partition_input_pitches") ||
          kernel->hasAttr("vrc.gather_logical_output_words") ||
          kernel->hasAttr("vrc.planned_input_texture_transposes") ||
          kernel->hasAttr("vrc.planned_output_texture_transpose") ||
          kernel->hasAttr("vrc.texel_format"))
        return kernel.emitError(
            "named Device kernel must leave texture layout to UdonCL");
      if (auto granule =
              kernel->getAttrOfType<IntegerAttr>("vrc.output_granule");
          granule && granule.getInt() != 1)
        return kernel.emitError(
            "named Device partial writes must use vrc.output_granule = 1");
      if (Attribute inPlace = kernel->getAttr("vrc.opencl_in_place")) {
        auto types = kernel.getArgumentTypes();
        auto buffer =
            types.empty() ? MemRefType() : dyn_cast<MemRefType>(types.front());
        auto words = kernel->getAttrOfType<IntegerAttr>("vrc.words");
        if (!isa<UnitAttr>(inPlace) || types.size() < 2 || !buffer ||
            types[1] != buffer ||
            llvm::any_of(types.drop_front(2),
                         [](Type type) {
                           return !type.isInteger(32) && !type.isF32();
                         }) ||
            !words || !buffer.hasStaticShape() ||
            buffer.getNumElements() != words.getInt() ||
            kernel->hasAttr("vrc.output_granule") ||
            kernel->hasAttr("vrc.argument_bounds"))
          return kernel.emitError(
              "in-place shader needs matching input and output "
              "textures and a complete output");
      }
      if (result.recipes.count(name) ||
          !result.kernels.try_emplace(name.str(), kernel).second)
        return kernel.emitError("duplicate named Device kernel '")
               << name << "'";
    }
    PassManager proof(&context);
    proof.addPass(::vrc::createProveSynthesizedGatherKernelsPass());
    if (failed(proof.run(*module)) || failed(loadRecipe(*module, result)) ||
        failed(loadReductionRecipe(*module, result)))
      return failure();
    result.modules.push_back(std::move(module));
  }
  return result;
}

FunctionType namedOpenCLSignature(gpu::GPUFuncOp kernel) {
  FunctionType signature = kernel.getFunctionType();
  if (!kernel->hasAttr("vrc.opencl_in_place"))
    return signature;
  SmallVector<Type> types(signature.getInputs());
  types.erase(types.begin() + 1);
  return FunctionType::get(kernel.getContext(), types, signature.getResults());
}

OwningOpRef<gpu::GPUModuleOp> cloneNamedUserDeviceKernel(gpu::GPUFuncOp kernel,
                                                         int32_t id) {
  auto module = cast<gpu::GPUModuleOp>(kernel->getParentOp()->clone());
  SymbolTable::setSymbolName(module, "device_gpu_" + std::to_string(id));
  (*module.getOps<gpu::GPUFuncOp>().begin())
      ->setAttr("vrc.kernel_id",
                Builder(kernel.getContext()).getI32IntegerAttr(id));
  return OwningOpRef<gpu::GPUModuleOp>(module);
}

std::set<std::string> collectOpenCLUserKernelNames(const llvm::Module &host) {
  std::set<std::string> created;
  for (const llvm::Function &function : host)
    for (const llvm::BasicBlock &block : function)
      for (const llvm::Instruction &instruction : block)
        if (auto *call = dyn_cast<llvm::CallBase>(&instruction))
          if (calls(call, "clCreateKernel") && call->arg_size() >= 2)
            if (std::optional<std::string> name =
                    constantString(call->getArgOperand(1)))
              created.insert(*name);
  return created;
}

void collectOpenCLUserKernelNames(ModuleOp host,
                                  std::set<std::string> &created) {
  host.walk([&](LLVM::CallOp call) {
    if (call.getCallee() != "clCreateKernel" ||
        call.getArgOperands().size() < 2)
      return;
    auto address = call.getArgOperands()[1].getDefiningOp<LLVM::AddressOfOp>();
    auto global =
        address ? host.lookupSymbol<LLVM::GlobalOp>(address.getGlobalNameAttr())
                : nullptr;
    auto name = global && global.getConstant() && global.getValue()
                    ? dyn_cast<StringAttr>(*global.getValue())
                    : nullptr;
    if (!name)
      return;
    StringRef value = name.getValue();
    if (value.consume_back(StringRef("\0", 1)) && !value.contains('\0'))
      created.insert(value.str());
  });
}

FailureOr<OpenCLUserKernelSet>
discoverOpenCLUserKernels(const std::set<std::string> &created,
                          const llvm::Module *device,
                          const NamedUserDeviceLibraries &namedDevices,
                          llvm::raw_ostream &diagnostics) {
  OpenCLUserKernelSet set;
  if (device)
    for (const llvm::Function &function : *device) {
      if (function.isDeclaration() ||
          function.getCallingConv() != llvm::CallingConv::SPIR_KERNEL)
        continue;
      if (namedDevices.kernels.count(function.getName().str()) ||
          namedDevices.recipes.count(function.getName())) {
        diagnostics << "duplicate OpenCL and MLIR Device kernel '"
                    << function.getName() << "'\n";
        return failure();
      }
      if (isLibraryKernel(function.getName()))
        set.libraryKernels.push_back(function.getName().str());
    }
  std::vector<OpenCLUserKernel> &kernels = set.kernels;
  int32_t id = firstOpenCLUserKernelId;
  for (const std::string &name : created) {
    const llvm::Function *function =
        device ? device->getFunction(name) : nullptr;
    if (namedDevices.privateParts.count(name)) {
      diagnostics << "OpenCL kernel " << name << " is a private output part\n";
      return failure();
    }
    auto named = namedDevices.kernels.find(name);
    auto recipe = namedDevices.recipes.find(name);
    if (isLibraryKernel(name) ||
        (recipe == namedDevices.recipes.end() &&
         named == namedDevices.kernels.end() &&
         (!function || function->isDeclaration() ||
          function->getCallingConv() != llvm::CallingConv::SPIR_KERNEL)))
      continue;
    OpenCLUserKernel kernel{name, id, 0, "", {}, {}, {}, {}};
    if (named != namedDevices.kernels.end() ||
        recipe != namedDevices.recipes.end()) {
      gpu::GPUFuncOp body = recipe != namedDevices.recipes.end()
                                ? recipe->second.parts.front().kernel
                                : named->second;
      if (recipe != namedDevices.recipes.end() &&
          !recipe->second.scratchShapes.empty())
        kernel.outputs.push_back(1);
      else if (recipe != namedDevices.recipes.end())
        for (const auto &part : recipe->second.parts)
          kernel.outputs.push_back(part.output);
      kernel.inPlace = recipe == namedDevices.recipes.end() &&
                       body->hasAttr("vrc.opencl_in_place");
      FunctionType signature = recipe != namedDevices.recipes.end()
                                   ? recipe->second.signature
                                   : namedOpenCLSignature(body);
      for (Type type : signature.getInputs())
        if (auto buffer = dyn_cast<MemRefType>(type)) {
          ++kernel.bufferCount;
          kernel.bufferBytes.push_back(buffer.getNumElements() * 4);
          kernel.bufferElementTypes.push_back(
              buffer.getElementType().isF32() ? "float32" : "int32");
        } else {
          kernel.scalarKinds.push_back(type.isF32() ? 'f' : 'i');
        }
      if (auto bounds = body->getAttrOfType<ArrayAttr>("vrc.argument_bounds"))
        for (Attribute attribute : bounds) {
          auto bound = cast<DictionaryAttr>(attribute);
          int64_t index = bound.getAs<IntegerAttr>("index").getInt();
          int64_t minimum = bound.getAs<IntegerAttr>("min").getInt();
          int64_t maximum = bound.getAs<IntegerAttr>("max").getInt();
          if (minimum < 0 || maximum > std::numeric_limits<int32_t>::max()) {
            diagnostics << "named Device kernel " << name
                        << " requires nonnegative i32 scalar bounds\n";
            return failure();
          }
          kernel.scalarBounds.push_back({static_cast<unsigned>(index),
                                         static_cast<int32_t>(minimum),
                                         static_cast<int32_t>(maximum)});
        }
    } else {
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
    }
    if (kernel.bufferCount == 0 ||
        kernel.bufferCount + kernel.scalarKinds.size() >
            32 /* UDONCL_AOT_KERNEL_CAPACITY */) {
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
      for (auto [index, bytes] : llvm::enumerate(kernel.bufferBytes))
        out << "  if (udoncl_mem_bytes(buffer" << index << ") < " << bytes
            << ")\n    return CL_INVALID_VALUE;\n";
      for (const auto &bound : kernel.scalarBounds)
        out << "  if (scalar" << bound.argument << " < " << bound.minimum
            << " || scalar" << bound.argument << " > " << bound.maximum
            << ")\n    return CL_INVALID_VALUE;\n";
      if (kernel.inPlace)
        out << "  if (udoncl_mem_flags(buffer0) & (CL_MEM_READ_ONLY | "
               "CL_MEM_WRITE_ONLY))\n    return CL_INVALID_OPERATION;\n";
      if (!kernel.outputs.empty()) {
        for (unsigned output : kernel.outputs) {
          out << "  if (udoncl_mem_flags(buffer" << output
              << ") & CL_MEM_READ_ONLY)\n    return CL_INVALID_OPERATION;\n";
          for (unsigned other = 0; other < kernel.bufferCount; ++other) {
            if (output == other)
              continue;
            out << "  if (udoncl_mem_physical_token(buffer" << other
                << ") == udoncl_mem_physical_token(buffer" << output
                << "))\n    return CL_INVALID_OPERATION;\n";
          }
        }
        out << "  udoncl_pending_resources_reset();\n";
        for (unsigned index = 0; index < kernel.bufferCount; ++index)
          out << "  if (udoncl_pending_resource_add(buffer" << index
              << ") != CL_SUCCESS)\n    return CL_OUT_OF_RESOURCES;\n";
      }
      if (kernel.outputs.empty() && !kernel.bufferBytes.empty())
        for (unsigned index = 0; index + 1 < kernel.bufferCount; ++index)
          out << "  if (udoncl_mem_physical_token(buffer" << index
              << ") == udoncl_mem_physical_token(buffer"
              << kernel.bufferCount - 1
              << "))\n    return CL_INVALID_OPERATION;\n";
      if (kernel.outputs.empty() && kernel.bufferCount == 1) {
        out << "  if (udoncl_prepare_resources(buffer0, 0, 0) != CL_SUCCESS)\n"
               "    return CL_OUT_OF_RESOURCES;\n";
      } else if (kernel.outputs.empty()) {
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
    SmallVector<int32_t> outputs(kernel.outputs.begin(), kernel.outputs.end());
    for (const std::string &type : kernel.bufferElementTypes)
      types.push_back(builder.getStringAttr(type));
    entries.push_back(builder.getDictionaryAttr({
        builder.getNamedAttr("buffer_count",
                             builder.getI32IntegerAttr(kernel.bufferCount)),
        builder.getNamedAttr("buffer_element_types",
                             builder.getArrayAttr(types)),
        builder.getNamedAttr("id", builder.getI32IntegerAttr(kernel.id)),
        builder.getNamedAttr("outputs", builder.getDenseI32ArrayAttr(outputs)),
        builder.getNamedAttr("in_place", builder.getBoolAttr(kernel.inPlace)),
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
                             const NamedUserDeviceLibraries &namedDevices,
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
  SmallVector<NamedAttribute> namedBufferSizes;
  std::set<int32_t> usedIds;
  for (const auto &[function, parsed] : declarations)
    usedIds.insert(parsed.id);
  int32_t nextPartId = lastOpenCLUserKernelId;
  OpBuilder symbols = OpBuilder::atBlockEnd(host.getBody());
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
    SmallVector<NamedAttribute> dispatch{
        builder.getNamedAttr("kernel_id", builder.getI32IntegerAttr(parsed.id)),
        builder.getNamedAttr("buffer_count",
                             builder.getI32IntegerAttr(parsed.bufferCount)),
        builder.getNamedAttr("global_size",
                             builder.getDenseI32ArrayAttr(extents))};
    if (auto recipe = namedDevices.recipes.find(parsed.kernel);
        recipe != namedDevices.recipes.end()) {
      auto scratch = builder.getArrayAttr(recipe->second.scratchShapes);
      bool reduction = !scratch.empty();
      gpu::GPUFuncOp last = recipe->second.parts.back().kernel;
      if (reduction && last.getKnownGridSizeAttr().asArrayRef() !=
                           ArrayRef<int32_t>(extents)) {
        diagnostics << "OpenCL launch of named Device reduction "
                    << parsed.kernel
                    << " disagrees with its logical program grid\n";
        return failure();
      }
      SmallVector<Attribute> parts;
      for (const auto &part : recipe->second.parts) {
        gpu::GPUFuncOp partKernel = part.kernel;
        auto grid =
            partKernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size");
        if (!reduction && grid.asArrayRef() != ArrayRef<int32_t>(extents)) {
          diagnostics << "OpenCL launch of named Device kernel "
                      << parsed.kernel
                      << " disagrees with its output part known_grid_size\n";
          return failure();
        }
        int32_t id = parsed.id;
        bool publicPart = reduction ? partKernel == last : parts.empty();
        if (!publicPart) {
          while (nextPartId >= firstOpenCLUserKernelId &&
                 usedIds.count(nextPartId))
            --nextPartId;
          if (nextPartId < firstOpenCLUserKernelId) {
            diagnostics << "no Device kernel IDs remain for output parts\n";
            return failure();
          }
          id = nextPartId--;
          usedIds.insert(id);
        }
        names[id] = partKernel.getName().str();

        SmallVector<Type> argumentTypes;
        for (int32_t argument : part.arguments.asArrayRef()) {
          if (argument < 0 && -int64_t{argument} <= scratch.size()) {
            argumentTypes.push_back(builder.getI32Type());
            continue;
          }
          if (argument < 0 || argument >= function.getNumArguments()) {
            diagnostics << "invalid output part argument in " << parsed.kernel
                        << '\n';
            return failure();
          }
          argumentTypes.push_back(function.getArgumentTypes()[argument]);
        }
        std::string symbol = "__vrc_dispatch_output_part_" + std::to_string(id);
        if (host.lookupSymbol(symbol)) {
          diagnostics << "output part symbol already defined: " << symbol
                      << '\n';
          return failure();
        }
        auto declaration = func::FuncOp::create(
            symbols, function.getLoc(), symbol,
            builder.getFunctionType(argumentTypes, {builder.getI32Type()}));
        declaration.setPrivate();

        SmallVector<int64_t> sizes;
        for (Type argument : partKernel.getArgumentTypes())
          if (auto buffer = dyn_cast<MemRefType>(argument))
            sizes.push_back(buffer.getNumElements() * 4);
        namedBufferSizes.push_back(builder.getNamedAttr(
            partKernel.getName(), builder.getDenseI64ArrayAttr(sizes)));
        SmallVector<NamedAttribute> description{
            builder.getNamedAttr("kernel_id", builder.getI32IntegerAttr(id)),
            builder.getNamedAttr("buffer_count",
                                 builder.getI32IntegerAttr(sizes.size())),
            builder.getNamedAttr("global_size", grid)};
        if (auto cost = partKernel->getAttr("vrc.fragment_cost"))
          description.push_back(builder.getNamedAttr("fragment_cost", cost));
        declaration->setAttr("vrc.device_dispatch",
                             builder.getDictionaryAttr(description));
        parts.push_back(builder.getDictionaryAttr({
            builder.getNamedAttr("callee", FlatSymbolRefAttr::get(declaration)),
            builder.getNamedAttr("arguments", part.arguments),
        }));
      }
      function->setAttr("vrc.device_dispatch_sequence",
                        builder.getArrayAttr(parts));
      if (reduction)
        function->setAttr("vrc.device_dispatch_scratch", scratch);
      continue;
    }
    auto named = namedDevices.kernels.find(parsed.kernel);
    if (named != namedDevices.kernels.end()) {
      gpu::GPUFuncOp kernel = named->second;
      auto declared =
          kernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size");
      if (declared.asArrayRef() != ArrayRef<int32_t>(extents)) {
        diagnostics << "OpenCL launch of named Device kernel " << parsed.kernel
                    << " disagrees with its known_grid_size\n";
        return failure();
      }
      SmallVector<int64_t> bufferSizes;
      for (Type argument : kernel.getFunctionType().getInputs())
        if (auto buffer = dyn_cast<MemRefType>(argument))
          bufferSizes.push_back(buffer.getNumElements() * 4);
      namedBufferSizes.push_back(builder.getNamedAttr(
          parsed.kernel, builder.getDenseI64ArrayAttr(bufferSizes)));
      if (auto cost = kernel->getAttr("vrc.fragment_cost"))
        dispatch.push_back(builder.getNamedAttr("fragment_cost", cost));
      if (kernel->hasAttr("vrc.opencl_in_place"))
        dispatch.push_back(
            builder.getNamedAttr("in_place", builder.getUnitAttr()));
    }
    function->setAttr("vrc.device_dispatch",
                      builder.getDictionaryAttr(dispatch));
  }
  if (!namedBufferSizes.empty())
    host->setAttr("vrc.named_device_buffer_sizes",
                  builder.getDictionaryAttr(namedBufferSizes));
  return names;
}

} // namespace udoncl
