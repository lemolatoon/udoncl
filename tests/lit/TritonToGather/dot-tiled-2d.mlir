// REQUIRES: triton
// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-triton-to-gather="buffer-sizes=215,311,297,273 program-grid=2,2,1" --canonicalize --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s
// CHECK-LABEL: gpu.func @tiled_dot_kernel
// CHECK-SAME: vrc.gather_proven
// CHECK-SAME: vrc.triton_program_grid = array<i32: 2, 2, 1>
// CHECK-DAG: scf.if
// CHECK-DAG: scf.while
// CHECK-NOT: arith.muli

module {
  tt.func public @tiled_dot_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<21> : tensor<8x1xi32>
    %cst_0 = arith.constant dense<23> : tensor<8x1xi32>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
    %cst_2 = arith.constant dense<15> : tensor<1x16xi32>
    %cst_3 = arith.constant dense<21> : tensor<1x16xi32>
    %cst_4 = arith.constant dense<11> : tensor<16x1xi32>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<8x16xf32>
    %cst_6 = arith.constant dense<17> : tensor<8x1xi32>
    %cst_7 = arith.constant dense<11> : tensor<1x16xi32>
    %cst_8 = arith.constant dense<13> : tensor<8x1xi32>
    %c16_i32 = arith.constant 16 : i32
    %c8_i32 = arith.constant 8 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.muli %0, %c8_i32 : i32
    %3 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %4 = tt.splat %2 : i32 -> tensor<8xi32>
    %5 = arith.addi %4, %3 : tensor<8xi32>
    %6 = tt.expand_dims %5 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %7 = arith.muli %1, %c16_i32 : i32
    %8 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %9 = tt.splat %7 : i32 -> tensor<16xi32>
    %10 = arith.addi %9, %8 : tensor<16xi32>
    %11 = tt.expand_dims %10 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %12 = arith.cmpi slt, %6, %cst_8 : tensor<8x1xi32>
    %13 = tt.expand_dims %8 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %14 = arith.cmpi slt, %13, %cst_7 : tensor<1x16xi32>
    %15 = tt.broadcast %12 : tensor<8x1xi1> -> tensor<8x16xi1>
    %16 = tt.broadcast %14 : tensor<1x16xi1> -> tensor<8x16xi1>
    %17 = arith.andi %15, %16 : tensor<8x16xi1>
    %18 = arith.muli %6, %cst_6 : tensor<8x1xi32>
    %19 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %20 = tt.addptr %19, %18 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %21 = tt.broadcast %20 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %22 = tt.broadcast %13 : tensor<1x16xi32> -> tensor<8x16xi32>
    %23 = tt.addptr %21, %22 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    %24 = tt.load %23, %17, %cst_5 : tensor<8x16x!tt.ptr<f32>>
    %25 = tt.expand_dims %8 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %26 = arith.cmpi slt, %25, %cst_4 : tensor<16x1xi32>
    %27 = arith.cmpi slt, %11, %cst_3 : tensor<1x16xi32>
    %28 = tt.broadcast %26 : tensor<16x1xi1> -> tensor<16x16xi1>
    %29 = tt.broadcast %27 : tensor<1x16xi1> -> tensor<16x16xi1>
    %30 = arith.andi %28, %29 : tensor<16x16xi1>
    %31 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %32 = tt.addptr %31, %25 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %33 = arith.muli %11, %cst_2 : tensor<1x16xi32>
    %34 = tt.broadcast %32 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x16x!tt.ptr<f32>>
    %35 = tt.broadcast %33 : tensor<1x16xi32> -> tensor<16x16xi32>
    %36 = tt.addptr %34, %35 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    %37 = tt.load %36, %30, %cst_1 : tensor<16x16x!tt.ptr<f32>>
    %38 = tt.broadcast %27 : tensor<1x16xi1> -> tensor<8x16xi1>
    %39 = arith.andi %15, %38 : tensor<8x16xi1>
    %40 = arith.muli %6, %cst_0 : tensor<8x1xi32>
    %41 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %42 = tt.addptr %41, %40 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %43 = tt.broadcast %42 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %44 = tt.broadcast %11 : tensor<1x16xi32> -> tensor<8x16xi32>
    %45 = tt.addptr %43, %44 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    %46 = tt.load %45, %39, %cst_5 : tensor<8x16x!tt.ptr<f32>>
    %47 = tt.dot %24, %37, %46 : tensor<8x16xf32> * tensor<16x16xf32> -> tensor<8x16xf32>
    %48 = arith.muli %6, %cst : tensor<8x1xi32>
    %49 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %50 = tt.addptr %49, %48 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %51 = tt.broadcast %50 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %52 = tt.addptr %51, %44 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    tt.store %52, %47, %39 : tensor<8x16x!tt.ptr<f32>>
    tt.return
  }
}
