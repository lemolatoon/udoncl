// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.29
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.29 > %t.30
// RUN: %FileCheck %s --check-prefix=STAGE30X < %t.30
// RUN: %FileCheck %s --check-prefix=STAGE30X1 < %t.30

// STAGE30X-DAG: udoncl.onnx_device_graph = true
// STAGE30X-DAG: udoncl.onnx_device_unsupported = []
// STAGE30X-DAG: arith.constant 1024 : i32
// STAGE30X1-COUNT-1: call @__vrc_opencl_dispatch_udonblas_arena_sgemm(
// STAGE30X1-NOT: call @__vrc_opencl_dispatch_udonblas_arena_sgemm(

module {
  func.func @main_graph(%input: tensor<1x1024xf32>) -> tensor<1x8xf32> {
    %weight = "onnx.Constant"() {
      value = dense<0.5> : tensor<1024x8xf32>
    } : () -> tensor<1024x8xf32>
    %result = "onnx.MatMul"(%input, %weight) :
        (tensor<1x1024xf32>, tensor<1024x8xf32>) -> tensor<1x8xf32>
    "onnx.Return"(%result) : (tensor<1x8xf32>) -> ()
  }
}
