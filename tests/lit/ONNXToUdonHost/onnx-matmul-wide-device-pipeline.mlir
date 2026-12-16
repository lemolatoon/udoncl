// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.31
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.31 > %t.32
// RUN: %FileCheck %s --check-prefix=STAGE32X '--implicit-check-not=call @__vrc_opencl_dispatch_udonblas_arena_sgemm(' < %t.32
// RUN: %FileCheck %s --check-prefix=STAGE32X1 < %t.32

// STAGE32X-DAG: udoncl.onnx_device_graph = true
// STAGE32X-DAG: udoncl.onnx_device_unsupported = []
// STAGE32X1-COUNT-1: call @__vrc_opencl_dispatch_udonblas_arena_sgemm_strided_batched(
// STAGE32X1-NOT: call @__vrc_opencl_dispatch_udonblas_arena_sgemm_strided_batched(

module {
  func.func @main_graph(%input: tensor<1x256xf32>) -> tensor<1x128xf32> {
    %weight = "onnx.Constant"() {
      value = dense<0.5> : tensor<256x128xf32>
    } : () -> tensor<256x128xf32>
    %result = "onnx.MatMul"(%input, %weight) :
        (tensor<1x256xf32>, tensor<256x128xf32>) -> tensor<1x128xf32>
    "onnx.Return"(%result) : (tensor<1x128xf32>) -> ()
  }
}
