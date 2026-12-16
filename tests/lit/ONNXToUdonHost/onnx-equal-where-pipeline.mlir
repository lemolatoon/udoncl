// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.45
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.45 > %t.46
// RUN: %FileCheck %s --check-prefix=STAGE46X '--implicit-check-not=call @udononnxEqual' '--implicit-check-not=call @udononnxWhere' < %t.46
// RUN: %FileCheck %s --check-prefix=STAGE46X1 < %t.46
// RUN: %FileCheck %s --check-prefix=STAGE46X2 < %t.46

// STAGE46X-DAG: udoncl.onnx_device_graph = true
// STAGE46X-DAG: udoncl.onnx_device_unsupported = []
// STAGE46X1-COUNT-1: call @__vrc_opencl_dispatch_udononnx_equal_f32
// STAGE46X1-NOT: call @__vrc_opencl_dispatch_udononnx_equal_f32
// STAGE46X2-COUNT-1: call @__vrc_opencl_dispatch_udononnx_where_f32
// STAGE46X2-NOT: call @__vrc_opencl_dispatch_udononnx_where_f32

module {
  func.func @main_graph(%input: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %sentinel = "onnx.Constant"() {
      value = dense<0.0> : tensor<f32>
    } : () -> tensor<f32>
    %replacement = "onnx.Constant"() {
      value = dense<1.0> : tensor<f32>
    } : () -> tensor<f32>
    %condition = "onnx.Equal"(%input, %sentinel) :
        (tensor<2x2xf32>, tensor<f32>) -> tensor<2x2xi1>
    %result = "onnx.Where"(%condition, %replacement, %input) :
        (tensor<2x2xi1>, tensor<f32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    "onnx.Return"(%result) : (tensor<2x2xf32>) -> ()
  }
}
