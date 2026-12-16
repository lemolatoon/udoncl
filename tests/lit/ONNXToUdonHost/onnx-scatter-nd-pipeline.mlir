// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.51
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.51 > %t.52
// RUN: %FileCheck %s --check-prefix=STAGE52X '--implicit-check-not=call @udononnxScatterND' < %t.52
// RUN: %FileCheck %s --check-prefix=STAGE52X1 < %t.52

// STAGE52X-DAG: udoncl.onnx_device_graph = true
// STAGE52X-DAG: udoncl.onnx_device_unsupported = []
// STAGE52X1-COUNT-1: call @__vrc_opencl_dispatch_udononnx_scatter_nd_f32
// STAGE52X1-NOT: call @__vrc_opencl_dispatch_udononnx_scatter_nd_f32

module {
  func.func @main_graph(%data: tensor<4xf32>, %updates: tensor<2xf32>)
      -> tensor<4xf32> {
    %indices = "onnx.Constant"() {
      value = dense<[[1], [3]]> : tensor<2x1xi64>
    } : () -> tensor<2x1xi64>
    %result = "onnx.ScatterND"(%data, %indices, %updates) {
      reduction = "none"
    } : (tensor<4xf32>, tensor<2x1xi64>, tensor<2xf32>) -> tensor<4xf32>
    "onnx.Return"(%result) : (tensor<4xf32>) -> ()
  }
}
