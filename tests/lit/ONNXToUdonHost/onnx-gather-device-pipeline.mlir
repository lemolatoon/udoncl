// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.39
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.39 > %t.40
// RUN: %FileCheck %s --check-prefix=STAGE40X '--implicit-check-not=call @udononnxGather' < %t.40
// RUN: %FileCheck %s --check-prefix=STAGE40X1 < %t.40

// STAGE40X-DAG: udoncl.onnx_device_graph = true
// STAGE40X-DAG: udoncl.onnx_device_unsupported = []
// STAGE40X1-COUNT-1: call @__vrc_opencl_dispatch_udononnx_gather_axis0_f32
// STAGE40X1-NOT: call @__vrc_opencl_dispatch_udononnx_gather_axis0_f32

#initializer = loc("Initializer_embedding.weight")
module {
  func.func @main_graph(%indices: tensor<1x3xi64>) -> tensor<1x3x4xf32> {
    %data = "onnx.Constant"() {
      value = dense<[
        [0.0, 1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0, 7.0],
        [8.0, 9.0, 10.0, 11.0],
        [12.0, 13.0, 14.0, 15.0],
        [16.0, 17.0, 18.0, 19.0]
      ]> : tensor<5x4xf32>
    } : () -> tensor<5x4xf32> loc(#initializer)
    %result = "onnx.Gather"(%data, %indices) {axis = 0 : si64} :
        (tensor<5x4xf32>, tensor<1x3xi64>) -> tensor<1x3x4xf32>
    "onnx.Return"(%result) : (tensor<1x3x4xf32>) -> ()
  }
}
