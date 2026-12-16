// REQUIRES: triton
// RUN: %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=256,128,128 program-grid=1,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s
// CHECK-LABEL: gpu.func @dot_default_kernel
// CHECK-SAME: vrc.gather_proven
// CHECK: arith.constant 0.000000e+00 : f32
// CHECK-COUNT-2: memref.load
// CHECK-NOT: memref.load
// CHECK: memref.store

module {
  tt.func public @dot_default_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<16x8xf32>
    %cst_0 = arith.constant dense<8> : tensor<16x1xi32>
    %cst_1 = arith.constant dense<16> : tensor<16x1xi32>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %2 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %4 = arith.muli %1, %cst_1 : tensor<16x1xi32>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %6 = tt.addptr %5, %4 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %7 = tt.expand_dims %0 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %8 = tt.broadcast %6 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x16x!tt.ptr<f32>>
    %9 = tt.broadcast %7 : tensor<1x16xi32> -> tensor<16x16xi32>
    %10 = tt.addptr %8, %9 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    %11 = tt.load %10 : tensor<16x16x!tt.ptr<f32>>
    %12 = arith.muli %1, %cst_0 : tensor<16x1xi32>
    %13 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %14 = tt.addptr %13, %12 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %15 = tt.broadcast %14 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x8x!tt.ptr<f32>>
    %16 = tt.broadcast %3 : tensor<1x8xi32> -> tensor<16x8xi32>
    %17 = tt.addptr %15, %16 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xi32>
    %18 = tt.load %17 : tensor<16x8x!tt.ptr<f32>>
    %19 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %20 = tt.addptr %19, %12 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %21 = tt.broadcast %20 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x8x!tt.ptr<f32>>
    %22 = tt.addptr %21, %16 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xi32>
    %23 = tt.dot %11, %18, %cst : tensor<16x16xf32> * tensor<16x8xf32> -> tensor<16x8xf32>
    tt.store %22, %23 : tensor<16x8x!tt.ptr<f32>>
    tt.return
  }
}
