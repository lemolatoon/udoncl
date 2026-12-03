// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// ONNX ReduceMean (ATen mean.dim) is a row-reduction root of the
// synthesized kernels: each output element counts over its 3 x 5 reduced
// elements (axes 0 and 2 of 3 x 4 x 5, keepdims 0), sums them in
// ascending order and multiplies the sum by 1 / 15. The Mul producing its
// input fuses into the loop.

module {
  func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @__udon_onnx_mul(tensor<3x4x5xf32>, tensor<3x4x5xf32>) -> tensor<3x4x5xf32>
      attributes {udon.onnx.operation = "Mul", udon.onnx.provider = "udonatenMul"}
  func.func private @__udon_onnx_mean(tensor<3x4x5xf32>) -> tensor<4xf32>
      attributes {udon.onnx.operation = "ReduceMeanV13", udon.onnx.provider = "udonatenMean"}
  func.func @main_graph(%x: tensor<3x4x5xf32> {onnx.name = "x"}) -> (tensor<4xf32> {onnx.name = "y"}) {
    %s = func.call @__udon_onnx_mul(%x, %x) : (tensor<3x4x5xf32>, tensor<3x4x5xf32>) -> tensor<3x4x5xf32>
    %y = func.call @__udon_onnx_mean(%s) {udon.onnx.attributes = {axes = [0, -1], keepdims = 0 : si64}}
        : (tensor<3x4x5xf32>) -> tensor<4xf32>
    return %y : tensor<4xf32>
  }
}

// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<60xf32>, %{{.*}}: memref<8192xf32>) kernel
// CHECK: scf.while
// CHECK: arith.cmpi ult, %{{.*}}, %c15_i32
// CHECK: %[[X:.*]] = memref.load
// CHECK: arith.mulf %[[X]], %[[X]]
// CHECK: arith.addf
// CHECK: arith.mulf %{{.*}}, %cst{{.*}} : f32
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven
