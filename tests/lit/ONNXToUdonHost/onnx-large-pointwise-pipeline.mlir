// RUN: %vrc-opt --udoncl-infer-onnx-shapes --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.17
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph=fuse-device-nodes=false --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.17 > %t.18
// RUN: %FileCheck %s --check-prefix=STAGE18X < %t.18
// RUN: %FileCheck %s --check-prefix=STAGE18X1 < %t.18
// RUN: %FileCheck %s --check-prefix=STAGE18X2 < %t.18
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.17 > %t.19
// RUN: %FileCheck %s --check-prefix=DISPATCH < %t.19
// RUN: %FileCheck %s --check-prefix=STAGE19X < %t.19

// STAGE18X-DAG: udoncl.onnx_device_graph = true
// STAGE18X-DAG: udoncl.onnx_device_unsupported = []
// STAGE18X1-COUNT-1: call @__vrc_opencl_dispatch_udondnn_large_op_tensor
// STAGE18X1-NOT: call @__vrc_opencl_dispatch_udondnn_large_op_tensor
// STAGE18X2-COUNT-2: call @__vrc_opencl_dispatch_udondnn_large_activation
// STAGE18X2-NOT: call @__vrc_opencl_dispatch_udondnn_large_activation
// DISPATCH: call @__vrc_opencl_dispatch_udononnx_fused_0(
// DISPATCH-NOT: call @__vrc_opencl_dispatch_
// STAGE19X-DAG: udoncl.onnx_device_graph = true
// STAGE19X-DAG: gpu.func @udononnx_fused_0(%arg0: memref<20000xf32>, %arg1: memref<24576xf32>) kernel
// STAGE19X-DAG: known_grid_size = array<i32: 8192, 3, 1>
// STAGE19X-DAG: call @__vrc_opencl_dispatch_udononnx_fused_0(

module {
  func.func @main_graph(%input: tensor<1x20000xf32>) -> tensor<1x20000xf32> {
    %product = "onnx.Mul"(%input, %input) :
        (tensor<1x20000xf32>, tensor<1x20000xf32>) -> tensor<1x20000xf32>
    %sigmoid = "onnx.Sigmoid"(%product) :
        (tensor<1x20000xf32>) -> tensor<1x20000xf32>
    %tanh = "onnx.Tanh"(%sigmoid) :
        (tensor<1x20000xf32>) -> tensor<1x20000xf32>
    "onnx.Return"(%tanh) : (tensor<1x20000xf32>) -> ()
  }
}
