// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.43
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.43 > %t.44
// RUN: %FileCheck %s --check-prefix=STAGE44X '--implicit-check-not=call @udononnxExpand' < %t.44
// RUN: %FileCheck %s --check-prefix=STAGE44X1 < %t.44

// STAGE44X-DAG: udoncl.onnx_device_graph = true
// STAGE44X-DAG: udoncl.onnx_device_unsupported = []
// STAGE44X1-COUNT-1: call @__vrc_opencl_dispatch_udononnx_expand_f32
// STAGE44X1-NOT: call @__vrc_opencl_dispatch_udononnx_expand_f32

module {
  func.func @main_graph(%input: tensor<1x4x1x4x64xf32>)
      -> tensor<1x4x8x4x64xf32> {
    %shape = "onnx.Constant"() {
      value = dense<[1, 4, 8, 4, 64]> : tensor<5xi64>
    } : () -> tensor<5xi64>
    %result = "onnx.Expand"(%input, %shape) :
        (tensor<1x4x1x4x64xf32>, tensor<5xi64>) ->
        tensor<1x4x8x4x64xf32>
    "onnx.Return"(%result) : (tensor<1x4x8x4x64xf32>) -> ()
  }
}
