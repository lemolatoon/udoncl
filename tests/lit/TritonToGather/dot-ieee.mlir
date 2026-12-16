// REQUIRES: triton
// RUN: %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=148,173,163,128 program-grid=1,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=148,172,163,128 program-grid=1,1,1" %s 2>&1 | %FileCheck %s --check-prefix=CAPACITY
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=148,173,163,128 program-grid=2,1,1" %s 2>&1 | %FileCheck %s --check-prefix=GRID
// RUN: %python %S/Inputs/replace.py %s "%26 : tensor<8x8xf32> *" "%26, inputPrecision = tf32 : tensor<8x8xf32> *" > %t.TF32
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=148,173,163,128 program-grid=1,1,1" %t.TF32 2>&1 | %FileCheck %s --check-prefix=TF32
// RUN: %python %S/Inputs/replace.py %s "dense<16>" "dense<15>" > %t.OVERLAP
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=148,173,163,128 program-grid=1,1,1" %t.OVERLAP 2>&1 | %FileCheck %s --check-prefix=OVERLAP
// RUN: %python %S/Inputs/replace.py %s "dense<19>" "dense<2147483647>" > %t.OVERFLOW
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=148,173,163,128 program-grid=1,1,1" %t.OVERFLOW 2>&1 | %FileCheck %s --check-prefix=OVERFLOW

// CHECK-LABEL: gpu.func @dot_kernel
// CHECK-SAME: known_grid_size = array<i32: 128, 1, 1>
// CHECK-SAME: vrc.gather_proven
// CHECK-SAME: vrc.triton_program_grid = array<i32: 1, 1, 1>
// CHECK: scf.while
// CHECK: arith.mulf
// CHECK: arith.addf
// CAPACITY: exceeds its input buffer capacity
// GRID: program-grid

// TF32: input_precision="ieee"
// OVERLAP: dense row-major store
// OVERFLOW: requires affine addressing

module {
  tt.func public @dot_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<16> : tensor<8x1xi32>
    %cst_0 = arith.constant dense<21> : tensor<8x1xi32>
    %cst_1 = arith.constant dense<11> : tensor<1x16xi32>
    %cst_2 = arith.constant dense<2> : tensor<1x8xi32>
    %cst_3 = arith.constant dense<19> : tensor<8x1xi32>
    %0 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %4 = arith.muli %1, %cst_3 : tensor<8x1xi32>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %6 = tt.addptr %5, %4 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %7 = tt.expand_dims %0 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %8 = arith.muli %7, %cst_2 : tensor<1x8xi32>
    %9 = tt.broadcast %6 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x8x!tt.ptr<f32>>
    %10 = tt.broadcast %8 : tensor<1x8xi32> -> tensor<8x8xi32>
    %11 = tt.addptr %9, %10 : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi32>
    %12 = tt.load %11 : tensor<8x8x!tt.ptr<f32>>
    %13 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %14 = tt.addptr %13, %1 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %15 = arith.muli %3, %cst_1 : tensor<1x16xi32>
    %16 = tt.broadcast %14 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %17 = tt.broadcast %15 : tensor<1x16xi32> -> tensor<8x16xi32>
    %18 = tt.addptr %16, %17 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    %19 = tt.load %18 : tensor<8x16x!tt.ptr<f32>>
    %20 = arith.muli %1, %cst_0 : tensor<8x1xi32>
    %21 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %22 = tt.addptr %21, %20 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %23 = tt.broadcast %22 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %24 = tt.broadcast %3 : tensor<1x16xi32> -> tensor<8x16xi32>
    %25 = tt.addptr %23, %24 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    %26 = tt.load %25 : tensor<8x16x!tt.ptr<f32>>
    %27 = tt.dot %12, %19, %26 : tensor<8x8xf32> * tensor<8x16xf32> -> tensor<8x16xf32>
    %28 = arith.muli %1, %cst : tensor<8x1xi32>
    %29 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %30 = tt.addptr %29, %28 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %31 = tt.broadcast %30 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %32 = tt.addptr %31, %24 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    tt.store %32, %27 : tensor<8x16x!tt.ptr<f32>>
    tt.return
  }
}
