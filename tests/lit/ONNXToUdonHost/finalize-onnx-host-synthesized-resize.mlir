// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// A nearest Resize by integer factors (UdonATen upsample_nearest) is a
// re-indexing node of the synthesized kernels: output coordinate o of an
// axis upsampled by two reads input coordinate o / 2.

// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<32xf32>, %{{.*}}: memref<8192xf32>) kernel
// CHECK: arith.divui %{{.*}}, %c2_i32
// CHECK: memref.load
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_resize(tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
    attributes {udon.onnx.operation = "Resize", udon.onnx.provider = "udonatenUpsampleNearest"}
func.func private @__static_scales() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 0 : i64, data = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>}}
func.func @main_graph(%x: tensor<1x2x4x4xf32> {onnx.name = "x"}) -> (tensor<1x2x8x8xf32> {onnx.name = "y"}) {
  %none = builtin.unrealized_conversion_cast to none
  %scales = func.call @__static_scales() : () -> tensor<4xf32>
  %y = func.call @__udon_onnx_resize(%x, %none, %scales, %none) {udon.onnx.attributes = {coordinate_transformation_mode = "asymmetric", mode = "nearest", nearest_mode = "floor"}}
      : (tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}
