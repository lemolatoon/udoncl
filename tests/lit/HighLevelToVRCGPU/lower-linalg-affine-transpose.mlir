// RUN: %vrc-opt --vrc-lower-linalg-gather --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s

// CHECK-LABEL: gpu.func @transposed_affine(
// CHECK-SAME: vrc.gather_proven
// CHECK: memref.load
// CHECK-NOT: memref.load
// CHECK: arith.mulf
// CHECK-NOT: memref.load
// CHECK: arith.addf
// CHECK-NOT: memref.load
// CHECK: memref.store
// CHECK-NOT: memref.load
// CHECK-NOT: memref.store
// CHECK-NOT: gpu.func

module {
  func.func @transposed_affine(%input: tensor<4x8xf32>) -> tensor<8x4xf32> {
    %out0 = tensor.empty() : tensor<8x4xf32>
    %transpose = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%input : tensor<4x8xf32>) outs(%out0 : tensor<8x4xf32>) {
    ^bb0(%lane: f32, %unused: f32):
      linalg.yield %lane : f32
    } -> tensor<8x4xf32>
    %out1 = tensor.empty() : tensor<8x4xf32>
    %affine = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%transpose : tensor<8x4xf32>) outs(%out1 : tensor<8x4xf32>) {
    ^bb0(%lane: f32, %unused: f32):
      %two = arith.constant 2.0 : f32
      %one = arith.constant 1.0 : f32
      %scaled = arith.mulf %lane, %two : f32
      %biased = arith.addf %scaled, %one : f32
      linalg.yield %biased : f32
    } -> tensor<8x4xf32>
    func.return %affine : tensor<8x4xf32>
  }
}
