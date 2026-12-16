// REQUIRES: triton
// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-triton-to-gather="buffer-sizes=32,32 program-grid=1,1,1" --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s
// RUN: not %vrc-opt --split-input-file --vrc-lower-triton-to-gather="buffer-sizes=32,32 program-grid=2,1,1" %s 2>&1 | %FileCheck %s --check-prefix=GRID

// GRID: one Triton program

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
  tt.func public @transposed_affine(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<4> : tensor<8x1xi32>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<8x4xf32>
    %cst_1 = arith.constant dense<2.000000e+00> : tensor<8x4xf32>
    %cst_2 = arith.constant dense<8> : tensor<4x1xi32>
    %0 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %1 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %3 = arith.muli %2, %cst_2 : tensor<4x1xi32>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x1x!tt.ptr<f32>>
    %5 = tt.addptr %4, %3 : tensor<4x1x!tt.ptr<f32>>, tensor<4x1xi32>
    %6 = tt.expand_dims %1 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %7 = tt.broadcast %5 : tensor<4x1x!tt.ptr<f32>> -> tensor<4x8x!tt.ptr<f32>>
    %8 = tt.broadcast %6 : tensor<1x8xi32> -> tensor<4x8xi32>
    %9 = tt.addptr %7, %8 : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %10 = tt.load %9 : tensor<4x8x!tt.ptr<f32>>
    %11 = tt.trans %10 {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
    %12 = arith.mulf %11, %cst_1 : tensor<8x4xf32>
    %13 = arith.addf %12, %cst_0 : tensor<8x4xf32>
    %14 = tt.expand_dims %1 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %15 = arith.muli %14, %cst : tensor<8x1xi32>
    %16 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %17 = tt.addptr %16, %15 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %18 = tt.expand_dims %0 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %19 = tt.broadcast %17 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x4x!tt.ptr<f32>>
    %20 = tt.broadcast %18 : tensor<1x4xi32> -> tensor<8x4xi32>
    %21 = tt.addptr %19, %20 : tensor<8x4x!tt.ptr<f32>>, tensor<8x4xi32>
    tt.store %21, %13 : tensor<8x4x!tt.ptr<f32>>
    tt.return
  }
}

// -----

module {
  tt.func public @transposed_affine(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<2> : tensor<8x1xi32>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<8x4xf32>
    %cst_1 = arith.constant dense<2.000000e+00> : tensor<8x4xf32>
    %cst_2 = arith.constant dense<8> : tensor<4x1xi32>
    %0 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %1 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %3 = arith.muli %2, %cst_2 : tensor<4x1xi32>
    %4 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x1x!tt.ptr<f32>>
    %5 = tt.addptr %4, %3 : tensor<4x1x!tt.ptr<f32>>, tensor<4x1xi32>
    %6 = tt.expand_dims %1 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %7 = tt.broadcast %5 : tensor<4x1x!tt.ptr<f32>> -> tensor<4x8x!tt.ptr<f32>>
    %8 = tt.broadcast %6 : tensor<1x8xi32> -> tensor<4x8xi32>
    %9 = tt.addptr %7, %8 : tensor<4x8x!tt.ptr<f32>>, tensor<4x8xi32>
    %10 = tt.load %9 : tensor<4x8x!tt.ptr<f32>>
    %11 = tt.trans %10 {order = array<i32: 1, 0>} : tensor<4x8xf32> -> tensor<8x4xf32>
    %12 = arith.mulf %11, %cst_1 : tensor<8x4xf32>
    %13 = arith.addf %12, %cst_0 : tensor<8x4xf32>
    %14 = tt.expand_dims %1 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %15 = arith.muli %14, %cst : tensor<8x1xi32>
    %16 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %17 = tt.addptr %16, %15 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %18 = tt.expand_dims %0 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %19 = tt.broadcast %17 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x4x!tt.ptr<f32>>
    %20 = tt.broadcast %18 : tensor<1x4xi32> -> tensor<8x4xi32>
    %21 = tt.addptr %19, %20 : tensor<8x4x!tt.ptr<f32>>, tensor<8x4xi32>
    // expected-error @below {{tensor view requires dense row-major loads and stores}}
    tt.store %21, %13 : tensor<8x4x!tt.ptr<f32>>
    tt.return
  }
}
