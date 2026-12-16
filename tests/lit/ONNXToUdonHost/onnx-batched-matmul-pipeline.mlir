// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.27
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.27 > %t.28
// RUN: %FileCheck %s --check-prefix=STAGE28X '--implicit-check-not=call @udonblasSgemmStridedBatched' < %t.28
// RUN: %FileCheck %s --check-prefix=STAGE28X1 < %t.28

// STAGE28X-DAG: udoncl.onnx_device_graph = true
// STAGE28X-DAG: udoncl.onnx_device_unsupported = []
// STAGE28X1-COUNT-1: call @__vrc_opencl_dispatch_udonblas_arena_sgemm_strided_batched
// STAGE28X1-NOT: call @__vrc_opencl_dispatch_udonblas_arena_sgemm_strided_batched

module {
  func.func @main_graph(%input: tensor<2x2x3xf32>) -> tensor<2x2x4xf32> {
    %weight = "onnx.Constant"() {
      value = dense<1.0> : tensor<1x3x4xf32>
    } : () -> tensor<1x3x4xf32>
    %result = "onnx.MatMul"(%input, %weight) :
        (tensor<2x2x3xf32>, tensor<1x3x4xf32>) -> tensor<2x2x4xf32>
    "onnx.Return"(%result) : (tensor<2x2x4xf32>) -> ()
  }
}
