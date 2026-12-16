#include "VRC/Conversion/RmsNormDeviceVariant.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/StringExtras.h"

using namespace mlir;

namespace vrc {
namespace {

gpu::GPUFuncOp readKernel(ModuleOp source) {
  if (!source || !llvm::hasSingleElement(source.getBody()->getOperations()))
    return {};
  auto carrier = dyn_cast<gpu::GPUModuleOp>(source.getBody()->front());
  if (!carrier || !llvm::hasSingleElement(carrier.getBody()->getOperations()))
    return {};
  auto kernel = dyn_cast<gpu::GPUFuncOp>(carrier.getBody()->front());
  if (!kernel || !kernel.isKernel() ||
      !kernel->hasAttr("vrc.synthesized_kernel") ||
      kernel->hasAttr("vrc.kernel_id") ||
      kernel->hasAttr("vrc.gather_proven") ||
      kernel->hasAttr("vrc.output_granule"))
    return {};
  auto profile = kernel->getAttrOfType<StringAttr>("vrc.profile");
  if (!profile || profile.getValue() != "gather-f32" ||
      !llvm::all_of(kernel.getName(),
                    [](char ch) { return ch == '_' || llvm::isAlnum(ch); }))
    return {};
  return kernel;
}

int64_t bufferWords(Type type) {
  auto memref = dyn_cast<MemRefType>(type);
  if (!memref || memref.getRank() != 1 || !memref.hasStaticShape() ||
      !memref.getElementType().isF32() || !memref.getLayout().isIdentity() ||
      memref.getMemorySpace())
    return 0;
  return memref.getNumElements();
}

bool matchesOutput(gpu::GPUFuncOp kernel, int64_t words) {
  auto grid = kernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size");
  auto workgroup = kernel->getAttrOfType<DenseI32ArrayAttr>("known_block_size");
  auto output = kernel->getAttrOfType<IntegerAttr>("vrc.words");
  return grid && grid.asArrayRef() == ArrayRef<int32_t>{int32_t(words), 1, 1} &&
         workgroup && workgroup.asArrayRef() == ArrayRef<int32_t>{1, 1, 1} &&
         output && output.getInt() == words;
}

FailureOr<StringAttr> importKernel(ModuleOp host, gpu::GPUFuncOp kernel) {
  auto carrier = kernel->getParentOfType<gpu::GPUModuleOp>();
  std::string callee = ("__vrc_opencl_dispatch_" + kernel.getName()).str();
  if (SymbolTable::lookupSymbolIn(host, carrier.getName()) ||
      SymbolTable::lookupSymbolIn(host, callee))
    return host.emitError("conflicting RMSNorm device symbol ") << callee;
  OpBuilder builder(host.getBodyRegion());
  builder.setInsertionPointToEnd(host.getBody());
  auto imported = cast<gpu::GPUModuleOp>(builder.clone(*carrier));
  auto importedKernel = *imported.getOps<gpu::GPUFuncOp>().begin();
  auto grid =
      importedKernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size");
  importedKernel->setAttr(
      "vrc.device_partition_texture_shape",
      builder.getDenseI32ArrayAttr(grid.asArrayRef().take_front(2)));
  SmallVector<Type> abi;
  SmallVector<int32_t> pitches;
  for (Type arg : kernel.getFunctionType().getInputs()) {
    if (int64_t words = bufferWords(arg)) {
      pitches.push_back(int32_t(words));
      abi.push_back(builder.getI32Type());
    } else {
      abi.push_back(arg);
    }
  }
  pitches.pop_back(); // The output shape supplies its pitch.
  importedKernel->setAttr("vrc.device_partition_input_pitches",
                          builder.getDenseI32ArrayAttr(pitches));
  auto declaration = func::FuncOp::create(
      builder, host.getLoc(), callee,
      builder.getFunctionType(abi, {builder.getI32Type()}));
  declaration.setPrivate();
  declaration->setAttr(
      "vrc.synthesized_dispatch",
      SymbolRefAttr::get(
          host.getContext(), carrier.getName(),
          {FlatSymbolRefAttr::get(host.getContext(), kernel.getName())}));
  return declaration.getSymNameAttr();
}

struct ImportRmsNormDeviceVariantPass
    : PassWrapper<ImportRmsNormDeviceVariantPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ImportRmsNormDeviceVariantPass)

  ImportRmsNormDeviceVariantPass() = default;
  ImportRmsNormDeviceVariantPass(const ImportRmsNormDeviceVariantPass &pass)
      : PassWrapper(pass) {}

  StringRef getArgument() const override {
    return "udoncl-import-rms-norm-device-variant";
  }
  StringRef getDescription() const override {
    return "Import a private two-pass weighted RMSNorm device implementation";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<arith::ArithDialect, func::FuncDialect, gpu::GPUDialect,
                math::MathDialect, memref::MemRefDialect, scf::SCFDialect>();
  }

  Option<std::string> reduce{
      *this, "reduce", llvm::cl::desc("Lowered RMSNorm reduction kernel")};
  Option<std::string> finalize{
      *this, "finalize", llvm::cl::desc("Lowered RMSNorm finalization kernel")};
  void runOnOperation() override {
    ModuleOp host = getOperation();
    if (reduce.empty() || finalize.empty() ||
        host->hasAttr(rmsNormDeviceVariantAttr)) {
      host.emitError(
          "requires exactly one RMSNorm reduce and finalize variant");
      return signalPassFailure();
    }
    auto reduceModule = parseSourceFile<ModuleOp>(reduce, &getContext());
    auto finalizeModule = parseSourceFile<ModuleOp>(finalize, &getContext());
    auto reduction = readKernel(reduceModule.get());
    auto finalization = readKernel(finalizeModule.get());
    if (!reduction || !finalization) {
      host.emitError("RMSNorm variant requires one unassigned full gather "
                     "kernel per file");
      return signalPassFailure();
    }
    auto reduceArgs = reduction.getFunctionType().getInputs();
    auto finalizeArgs = finalization.getFunctionType().getInputs();
    if (reduceArgs.size() != 2 || reduction.getFunctionType().getNumResults()) {
      reduction.emitError(
          "RMSNorm reduce ABI requires input and partials buffers");
      return signalPassFailure();
    }
    int64_t width = bufferWords(reduceArgs[0]);
    int64_t partials = bufferWords(reduceArgs[1]);
    if (width < 1 || width > 4096 || partials != (width + 63) / 64 ||
        !matchesOutput(reduction, partials)) {
      reduction.emitError(
          "RMSNorm reduce ABI requires one partial per 64 input words");
      return signalPassFailure();
    }
    if (finalizeArgs.size() != 5 ||
        finalization.getFunctionType().getNumResults() ||
        bufferWords(finalizeArgs[0]) != width ||
        bufferWords(finalizeArgs[1]) != partials ||
        bufferWords(finalizeArgs[2]) != width ||
        bufferWords(finalizeArgs[3]) != width || !finalizeArgs[4].isF32() ||
        !matchesOutput(finalization, width)) {
      finalization.emitError("RMSNorm finalize ABI requires input, partials, "
                             "weights, output and scalar f32 epsilon");
      return signalPassFailure();
    }
    auto reduceSymbol = importKernel(host, reduction);
    if (failed(reduceSymbol))
      return signalPassFailure();
    auto finalizeSymbol = importKernel(host, finalization);
    if (failed(finalizeSymbol))
      return signalPassFailure();
    Builder builder(&getContext());
    host->setAttr(
        rmsNormDeviceVariantAttr,
        builder.getDictionaryAttr({
            builder.getNamedAttr("width", builder.getI64IntegerAttr(width)),
            builder.getNamedAttr("partials",
                                 builder.getI64IntegerAttr(partials)),
            builder.getNamedAttr("reduce", *reduceSymbol),
            builder.getNamedAttr("finalize", *finalizeSymbol),
        }));
  }
};

} // namespace

void registerImportRmsNormDeviceVariantPass() {
  PassRegistration<ImportRmsNormDeviceVariantPass>();
}

} // namespace vrc
