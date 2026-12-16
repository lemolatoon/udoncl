// RUN: %vrc-opt --udoncl-infer-onnx-shapes --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.13
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.13 > %t.14
// RUN: %FileCheck %s --check-prefix=STAGE14X '--implicit-check-not=call @udononnxTranspose' < %t.14
// RUN: %FileCheck %s --check-prefix=STAGE14X1 < %t.14

// STAGE14X-DAG: udoncl.onnx_device_graph = true
// STAGE14X-DAG: udoncl.onnx_device_unsupported = []
// STAGE14X1-COUNT-1: call @__vrc_opencl_dispatch_udononnx_transpose_f32
// STAGE14X1-NOT: call @__vrc_opencl_dispatch_udononnx_transpose_f32

module {
  func.func @main_graph(%input: tensor<1x4x32x64xf32>)
      -> tensor<1x32x4x64xf32> {
    %result = "onnx.Transpose"(%input) {
      perm = [0, 2, 1, 3]
    } : (tensor<1x4x32x64xf32>) -> tensor<1x32x4x64xf32>
    "onnx.Return"(%result) : (tensor<1x32x4x64xf32>) -> ()
  }
}
