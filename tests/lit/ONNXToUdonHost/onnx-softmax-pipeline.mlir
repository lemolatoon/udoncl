// RUN: %vrc-opt --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.56
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.56 > %t.57
// RUN: %FileCheck %s --check-prefix=STAGE57X '--implicit-check-not=call @udondnnSoftmaxForward' < %t.57
// RUN: %FileCheck %s --check-prefix=STAGE57X1 < %t.57

// STAGE57X-DAG: udoncl.onnx_device_graph = true
// STAGE57X-DAG: udoncl.onnx_device_unsupported = []
// STAGE57X1-COUNT-1: call @__vrc_opencl_dispatch_udondnn_arena_softmax
// STAGE57X1-NOT: call @__vrc_opencl_dispatch_udondnn_arena_softmax

module {
  func.func @main_graph(%input: tensor<1x2x3xf32>) -> tensor<1x2x3xf32> {
    %result = "onnx.Softmax"(%input) {
      axis = -1 : si64
    } : (tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
    "onnx.Return"(%result) : (tensor<1x2x3xf32>) -> ()
  }
}
