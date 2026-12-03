// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// ONNX Erf (ATen erf) has no library Device kernel; it is a per-element
// node of the synthesized kernels. HLSL has no erf, so the kernel selects
// between x + x P(x^2) and the signed 1 - exp(Q(min(|x|, 4))) at
// |x| = 0.927734375; it fuses with the Mul that reads it.

module {
  func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @__udon_onnx_erf(tensor<4x8xf32>) -> tensor<4x8xf32>
      attributes {udon.onnx.operation = "Erf", udon.onnx.provider = "udonatenErf"}
  func.func private @__udon_onnx_mul(tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
      attributes {udon.onnx.operation = "Mul", udon.onnx.provider = "udonatenMul"}
  func.func @main_graph(%x: tensor<4x8xf32> {onnx.name = "x"}) -> (tensor<4x8xf32> {onnx.name = "y"}) {
    %e = func.call @__udon_onnx_erf(%x) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %y = func.call @__udon_onnx_mul(%e, %x) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %y : tensor<4x8xf32>
  }
}

// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<32xf32>, %{{.*}}: memref<8192xf32>) kernel
// CHECK: %[[X:.*]] = memref.load
// CHECK: arith.cmpf olt, %[[X]]
// CHECK: math.exp
// CHECK: arith.cmpf ogt
// CHECK: %[[E:.*]] = arith.select
// CHECK-NEXT: arith.mulf %[[E]], %[[X]]
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven
