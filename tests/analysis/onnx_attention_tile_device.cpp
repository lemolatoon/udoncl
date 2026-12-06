#include "ONNXHostFusionKernel.h"
#include "TiledAttentionDevice.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/VRCGPU/VRCGPUDialect.h"
#include "VRC/Target/HLSL/Emitter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, func::FuncDialect, gpu::GPUDialect,
                  math::MathDialect, memref::MemRefDialect, scf::SCFDialect,
                  ::vrc::vrcgpu::VRCGPUDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  Builder builder(&context);
  OwningOpRef<ModuleOp> module = ModuleOp::create(builder.getUnknownLoc());

  // A base of 8189 makes this seven-word window straddle the boundary
  // between the two 8192-word rows of its input. The output is one packed row.
  auto window = ::vrc::createAttentionTileWindowKernel(*module, 8200, 7, 8193);
  auto same = ::vrc::createAttentionTileWindowKernel(*module, 8200, 7, 8193);
  auto concat = ::vrc::createAttentionTileConcatKernel(*module, 5, 6);
  if (failed(window) || failed(same) || failed(concat) || *window != *same)
    return 1;
  {
    ScopedDiagnosticHandler swallow(&context,
                                    [](Diagnostic &) { return success(); });
    if (succeeded(
            ::vrc::createAttentionTileWindowKernel(*module, 8200, 7, 8194)) ||
        succeeded(::vrc::createAttentionTileWindowKernel(*module, 8200, 7, -1)))
      return 2;
  }
  int32_t nextKernel = 1;
  module->walk([&](gpu::GPUFuncOp kernel) {
    kernel->setAttr("vrc.kernel_id", builder.getI32IntegerAttr(nextKernel++));
  });
  if (nextKernel != 3 || failed(verify(*module)))
    return 3;

  for (StringRef format : {"rgba32_float", "rgba8_unorm"}) {
    if (argc == 2 && format != argv[1])
      continue;
    OwningOpRef<ModuleOp> lowered = cast<ModuleOp>((*module)->clone());
    // A legacy shared surface may be present when these kernels are linked.
    (*lowered)->setAttr("vrc.texture_shape",
                        builder.getDenseI32ArrayAttr({8192, 16}));
    (*lowered)->setAttr("vrc.texel_format", builder.getStringAttr(format));
    PassManager passes(&context);
    passes.addPass(::vrc::createProveSynthesizedGatherKernelsPass());
    passes.addPass(::vrc::createLowerGatherDevicePass());
    if (failed(passes.run(*lowered)) || failed(verify(*lowered)))
      return 4;

    auto kernels = lowered->getOps<::vrc::vrcgpu::KernelOp>();
    if (llvm::range_size(kernels) != 2)
      return 5;
    for (auto kernel : kernels) {
      bool isWindow = kernel.getKernelId() == 1;
      int32_t expectedWidth = isWindow ? 8 : 12;
      auto shape =
          kernel->getAttrOfType<DenseI32ArrayAttr>("vrc.texture_shape");
      if (!shape || shape.asArrayRef() != ArrayRef<int32_t>{expectedWidth, 1})
        return 5;
      std::string text;
      llvm::raw_string_ostream shader(text);
      if (failed(::vrc::emitFragmentHLSL(kernel, shader)))
        return 6;
      if (isWindow && !StringRef(text).contains("int _VRC_Arg2"))
        return 7;
      if (isWindow && format == "rgba32_float") {
        bool correctPitch = false;
        kernel.walk([&](::vrc::vrcgpu::WordLoadOp load) {
          correctPitch |=
              load.getRowPitch() == 8192 && load.getElementCount() == 8200;
        });
        if (!correctPitch)
          return 8;
      }
    }
  }

  // A short unscaled Softmax fits the library, but the compact tile graph
  // needs its own physically sized destination and fixed synthesized kernel.
  ::vrc::GraphRecord graph;
  auto shape = RankedTensorType::get({2, 8}, builder.getF32Type());
  ::vrc::TensorRecord tensor;
  tensor.type = shape;
  graph.tensors = {tensor, tensor};
  graph.inputs = {0};
  graph.outputs = {1};
  graph.nodes = {{"Softmax",
                  "udondnnSoftmaxForward",
                  {0},
                  1,
                  builder.getDictionaryAttr({}),
                  std::nullopt}};
  ::vrc::DeviceFusion fusion(graph, {0}, true);
  ::vrc::DeviceFusionKernels compact(*module, fusion, {}, "test_compact");
  auto softmax = compact.dispatch(0);
  auto repeated = compact.dispatch(0);
  if (failed(softmax) || failed(repeated) ||
      softmax->callee != repeated->callee ||
      softmax->callee != "__vrc_opencl_dispatch_test_compact_0" ||
      !softmax->statisticsCallee.empty() || softmax->leaves != ArrayRef(0u))
    return 9;

  return 0;
}
