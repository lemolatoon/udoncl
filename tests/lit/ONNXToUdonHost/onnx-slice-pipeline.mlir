// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.41
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.41 > %t.42
// RUN: %FileCheck %s --check-prefix=STAGE42X '--implicit-check-not=call @udononnxSlice' < %t.42
// RUN: %FileCheck %s --check-prefix=STAGE42X1 < %t.42

// STAGE42X-DAG: udoncl.onnx_device_graph = true
// STAGE42X1-COUNT-1: call @__vrc_opencl_dispatch_udononnx_slice_f32
// STAGE42X1-NOT: call @__vrc_opencl_dispatch_udononnx_slice_f32

module {
  func.func @main_graph(%input: tensor<2x4xf32>) -> tensor<2x2xf32> {
    %starts = "onnx.Constant"() {
      value = dense<1> : tensor<1xi64>
    } : () -> tensor<1xi64>
    %ends = "onnx.Constant"() {
      value = dense<4> : tensor<1xi64>
    } : () -> tensor<1xi64>
    %axes = "onnx.Constant"() {
      value = dense<1> : tensor<1xi64>
    } : () -> tensor<1xi64>
    %steps = "onnx.Constant"() {
      value = dense<2> : tensor<1xi64>
    } : () -> tensor<1xi64>
    %result = "onnx.Slice"(%input, %starts, %ends, %axes, %steps) :
        (tensor<2x4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>,
         tensor<1xi64>) -> tensor<2x2xf32>
    "onnx.Return"(%result) : (tensor<2x2xf32>) -> ()
  }
}
