// RUN: %vrc-opt --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.53
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph=fuse-device-nodes=false --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.53 > %t.54
// RUN: %FileCheck %s --check-prefix=STAGE54X < %t.54
// RUN: %FileCheck %s --check-prefix=STAGE54X1 < %t.54
// RUN: %FileCheck %s --check-prefix=STAGE54X2 < %t.54
// RUN: %FileCheck %s --check-prefix=STAGE54X3 < %t.54
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.53 > %t.55
// RUN: %FileCheck %s --check-prefix=DISPATCH < %t.55
// RUN: %FileCheck %s --check-prefix=STAGE55X < %t.55
// RUN: %FileCheck %s --check-prefix=STAGE55X1 < %t.55

// STAGE54X-DAG: udoncl.onnx_device_graph = true
// STAGE54X-DAG: udoncl.onnx_device_unsupported = []
// STAGE54X1-COUNT-1: call @__vrc_opencl_dispatch_udononnx_expand_f32
// STAGE54X1-NOT: call @__vrc_opencl_dispatch_udononnx_expand_f32
// STAGE54X2-COUNT-1: call @__vrc_opencl_dispatch_udononnx_transpose_f32
// STAGE54X2-NOT: call @__vrc_opencl_dispatch_udononnx_transpose_f32
// STAGE54X3-COUNT-1: call @__vrc_opencl_dispatch_udondnn_large_op_tensor
// STAGE54X3-NOT: call @__vrc_opencl_dispatch_udondnn_large_op_tensor
// DISPATCH: call @__vrc_opencl_dispatch_udononnx_fused_0(
// DISPATCH-NOT: call @__vrc_opencl_dispatch_
// STAGE55X-DAG: udoncl.onnx_device_graph = true
// STAGE55X-DAG: gpu.func @udononnx_fused_0(%arg0: memref<16384xf32>, %arg1: memref<1xf32>, %arg2: memref<131072xf32>) kernel
// STAGE55X-DAG: vrc.fragment_cost = {loads = 2 : i64}
// STAGE55X1-COUNT-2: memref.load
// STAGE55X1-NOT: memref.load
// STAGE55X-DAG: call @__vrc_opencl_dispatch_udononnx_fused_0(

module {
  func.func @main_graph(%input: tensor<1x4x1x64x64xf32>,
                        %scale: tensor<1xf32>)
      -> tensor<1x32x64x64xf32> {
    %expanded_shape = "onnx.Constant"() {
      value = dense<[1, 4, 8, 64, 64]> : tensor<5xi64>
    } : () -> tensor<5xi64>
    %expanded = "onnx.Expand"(%input, %expanded_shape) :
        (tensor<1x4x1x64x64xf32>, tensor<5xi64>) ->
        tensor<1x4x8x64x64xf32>
    %reshaped_shape = "onnx.Constant"() {
      value = dense<[1, 32, 64, 64]> : tensor<4xi64>
    } : () -> tensor<4xi64>
    %reshaped = "onnx.Reshape"(%expanded, %reshaped_shape) {
      allowzero = 0 : si64
    } : (tensor<1x4x8x64x64xf32>, tensor<4xi64>) ->
        tensor<1x32x64x64xf32>
    %transposed = "onnx.Transpose"(%reshaped) {
      perm = [0, 1, 3, 2]
    } : (tensor<1x32x64x64xf32>) -> tensor<1x32x64x64xf32>
    %result = "onnx.Mul"(%transposed, %scale) :
        (tensor<1x32x64x64xf32>, tensor<1xf32>) ->
        tensor<1x32x64x64xf32>
    "onnx.Return"(%result) : (tensor<1x32x64x64xf32>) -> ()
  }
}
