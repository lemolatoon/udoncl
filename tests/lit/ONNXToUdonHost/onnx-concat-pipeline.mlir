// RUN: %vrc-opt --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.35
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.35 > %t.36
// RUN: %FileCheck %s --check-prefix=STAGE36X '--implicit-check-not=call @udononnxConcat' < %t.36
// RUN: %FileCheck %s --check-prefix=STAGE36X1 < %t.36

// STAGE36X-DAG: udoncl.onnx_device_graph = true
// STAGE36X1-COUNT-1: call @__vrc_opencl_dispatch_udononnx_concat2_f32
// STAGE36X1-NOT: call @__vrc_opencl_dispatch_udononnx_concat2_f32

module {
  func.func @main_graph(%left: tensor<2x1xf32>, %right: tensor<2x2xf32>)
      -> tensor<2x3xf32> {
    %result = "onnx.Concat"(%left, %right) {
      axis = 1 : si64
    } : (tensor<2x1xf32>, tensor<2x2xf32>) -> tensor<2x3xf32>
    "onnx.Return"(%result) : (tensor<2x3xf32>) -> ()
  }
}
