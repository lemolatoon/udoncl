// RUN: %vrc-opt --udoncl-infer-onnx-shapes --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.15
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.15 > %t.16
// RUN: %FileCheck %s --check-prefix=STAGE16X '--implicit-check-not=call @udononnxSlice' < %t.16
// RUN: %FileCheck %s --check-prefix=STAGE16X1 < %t.16

// STAGE16X-DAG: udoncl.onnx_device_graph = true
// STAGE16X-DAG: udoncl.onnx_device_unsupported = []
// STAGE16X1-COUNT-1: call @__vrc_opencl_dispatch_udononnx_slice_f32
// STAGE16X1-NOT: call @__vrc_opencl_dispatch_udononnx_slice_f32

module {
  func.func @main_graph(%input: tensor<1x32x4x64xf32>)
      -> tensor<1x32x4x32xf32> {
    %starts = "onnx.Constant"() {
      value = dense<[32]> : tensor<1xi64>
    } : () -> tensor<1xi64>
    %ends = "onnx.Constant"() {
      value = dense<[64]> : tensor<1xi64>
    } : () -> tensor<1xi64>
    %axes = "onnx.Constant"() {
      value = dense<[3]> : tensor<1xi64>
    } : () -> tensor<1xi64>
    %steps = "onnx.Constant"() {
      value = dense<[1]> : tensor<1xi64>
    } : () -> tensor<1xi64>
    %result = "onnx.Slice"(%input, %starts, %ends, %axes, %steps) :
        (tensor<1x32x4x64xf32>, tensor<1xi64>, tensor<1xi64>,
         tensor<1xi64>, tensor<1xi64>) -> tensor<1x32x4x32xf32>
    "onnx.Return"(%result) : (tensor<1x32x4x32xf32>) -> ()
  }
}
