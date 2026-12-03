// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// ONNX Pow (ATen pow) has no library Device kernel; it is a per-element
// node of the synthesized kernels. A run-time exponent goes through
// exp(y log |x|) with the sign of an odd integer y; a constant exponent
// ATen's pow_tensor_scalar special-cases, such as 3, is exact products.

module {
  func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @__udon_onnx_pow(tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
      attributes {udon.onnx.operation = "Pow", udon.onnx.provider = "udonatenPow"}
  func.func private @__udon_onnx_cube(tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
      attributes {udon.onnx.operation = "Pow", udon.onnx.provider = "udonatenPow"}
  func.func private @__static_three() -> tensor<f32>
      attributes {udoncl.static_tensor = {byte_length = 4 : i64, id = 0 : i64, data = dense<3.0> : tensor<f32>}}
  func.func @main_graph(%x: tensor<4x8xf32> {onnx.name = "x"}, %e: tensor<8xf32> {onnx.name = "e"}) -> (tensor<4x8xf32> {onnx.name = "y"}) {
    %three = func.call @__static_three() : () -> tensor<f32>
    %p = func.call @__udon_onnx_pow(%x, %e) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
    %y = func.call @__udon_onnx_cube(%p, %three) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
    return %y : tensor<4x8xf32>
  }
}

// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<32xf32>, %{{.*}}: memref<8xf32>, %{{.*}}: memref<8192xf32>) kernel
// CHECK: math.log
// CHECK: math.exp
// CHECK: math.floor
// CHECK: arith.ori
// CHECK-NEXT: %[[P:.*]] = arith.select
// CHECK-NEXT: %[[S:.*]] = arith.mulf %[[P]], %[[P]]
// CHECK-NEXT: arith.mulf %[[S]], %[[P]]
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven
