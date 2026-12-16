// RUN: %vrc-opt --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.37
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.37 > %t.38
// RUN: %FileCheck %s --check-prefix=STAGE38X '--implicit-check-not=call @udononnxConcat' < %t.38
// RUN: %FileCheck %s --check-prefix=STAGE38X1 < %t.38

// STAGE38X-DAG: udoncl.onnx_device_graph = true
// STAGE38X-DAG: udoncl.onnx_device_unsupported = []
// STAGE38X1-COUNT-1: call @__vrc_opencl_dispatch_udononnx_concat2_f32
// STAGE38X1-NOT: call @__vrc_opencl_dispatch_udononnx_concat2_f32

module {
  func.func @main_graph(%left: tensor<1x32x4x32xf32>,
                        %right: tensor<1x32x4x32xf32>)
      -> tensor<1x32x4x64xf32> {
    %result = "onnx.Concat"(%left, %right) {axis = 3 : si64} :
        (tensor<1x32x4x32xf32>, tensor<1x32x4x32xf32>) ->
        tensor<1x32x4x64xf32>
    "onnx.Return"(%result) : (tensor<1x32x4x64xf32>) -> ()
  }
}
