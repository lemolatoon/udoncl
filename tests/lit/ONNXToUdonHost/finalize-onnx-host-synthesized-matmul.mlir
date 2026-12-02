// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// A MatMul beyond the arena SGEMM kernels (2097152 output words, more than
// the 1048576 the wide kernel launches) runs as a synthesized kernel: one
// fragment per output word sums the 512 products in one counted loop, with
// the left batch axis broadcast. The scaling Mul of its left operand fuses
// into it.

module {
  func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @__udon_onnx_mul(tensor<1x4096x512xf32>, tensor<f32>) -> tensor<1x4096x512xf32>
      attributes {udon.onnx.operation = "Mul", udon.onnx.provider = "udonatenMul"}
  func.func private @__udon_onnx_matmul(tensor<1x4096x512xf32>, tensor<512x512xf32>) -> tensor<1x4096x512xf32>
      attributes {udon.onnx.operation = "MatMul", udon.onnx.provider = "udonblasSgemm"}
  func.func private @__static_scale() -> tensor<f32>
      attributes {udoncl.static_tensor = {byte_length = 4 : i64, id = 0 : i64, data = dense<1.250000e-01> : tensor<f32>}}
  func.func @main_graph(%x: tensor<1x4096x512xf32> {onnx.name = "x"}, %w: tensor<512x512xf32> {onnx.name = "w"})
      -> (tensor<1x4096x512xf32> {onnx.name = "y"}) {
    %scale = func.call @__static_scale() : () -> tensor<f32>
    %scaled = func.call @__udon_onnx_mul(%x, %scale) : (tensor<1x4096x512xf32>, tensor<f32>) -> tensor<1x4096x512xf32>
    %y = func.call @__udon_onnx_matmul(%scaled, %w) : (tensor<1x4096x512xf32>, tensor<512x512xf32>) -> tensor<1x4096x512xf32>
    return %y : tensor<1x4096x512xf32>
  }
}

// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<2097152xf32>, %{{.*}}: memref<262144xf32>, %{{.*}}: memref<2097152xf32>) kernel
// CHECK: scf.while
// CHECK: arith.cmpi ult, %{{.*}}, %c512_i32
// CHECK: arith.mulf %{{.*}}, %cst
// CHECK: arith.mulf
// CHECK: arith.addf
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven
