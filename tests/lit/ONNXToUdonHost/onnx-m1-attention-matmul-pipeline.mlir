// RUN: %vrc-opt --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.33
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.33 > %t.34
// RUN: %FileCheck %s --check-prefix=STAGE34X < %t.34

// STAGE34X-DAG: udoncl.onnx_device_graph = true
// STAGE34X-DAG: call @__vrc_opencl_dispatch_udonblas_arena_sgemm_strided_batched

module {
  func.func @main_graph(
      %query: tensor<1x32x1x64xf32>,
      %keys: tensor<1x32x64x64xf32>) -> tensor<1x32x1x64xf32> {
    %result = "onnx.MatMul"(%query, %keys) :
        (tensor<1x32x1x64xf32>, tensor<1x32x64x64xf32>)
        -> tensor<1x32x1x64xf32>
    "onnx.Return"(%result) : (tensor<1x32x1x64xf32>) -> ()
  }
}
