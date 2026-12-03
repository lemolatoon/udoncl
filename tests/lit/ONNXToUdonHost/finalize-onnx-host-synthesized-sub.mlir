// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// ONNX Sub (ATen sub, alpha 1) has no library Device kernel of its own; it
// is a per-element node of the synthesized kernels. A constant scalar
// subtrahend is an immediate, and the Sub fuses with the Mul that reads it.

module {
  func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @__udon_onnx_sub(tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
      attributes {udon.onnx.operation = "Sub", udon.onnx.provider = "udonatenSub"}
  func.func private @__udon_onnx_mul(tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
      attributes {udon.onnx.operation = "Mul", udon.onnx.provider = "udonatenMul"}
  func.func private @__static_root2() -> tensor<f32>
      attributes {udoncl.static_tensor = {byte_length = 4 : i64, id = 0 : i64, data = dense<1.41421354> : tensor<f32>}}
  func.func @main_graph(%x: tensor<4x8xf32> {onnx.name = "x"}) -> (tensor<4x8xf32> {onnx.name = "y"}) {
    %d = func.call @__static_root2() : () -> tensor<f32>
    %q = func.call @__udon_onnx_sub(%x, %d) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
    %y = func.call @__udon_onnx_mul(%q, %x) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %y : tensor<4x8xf32>
  }
}

// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<32xf32>, %{{.*}}: memref<8192xf32>) kernel
// CHECK: %[[X:.*]] = memref.load
// CHECK: %[[Q:.*]] = arith.subf %[[X]], %cst
// CHECK: arith.mulf %[[Q]], %[[X]]
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven
