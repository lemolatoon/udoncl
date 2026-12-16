// REQUIRES: triton
// RUN: %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=295,479,297,273 program-grid=2,2,1" --canonicalize --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s
// RUN: %python %S/Inputs/replace.py %s "tt.dot %42, %54, %arg5" "tt.dot %42, %54, %23" > %t.ACCUMULATOR
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=295,479,297,273 program-grid=2,2,1" %t.ACCUMULATOR 2>&1 | %FileCheck %s --check-prefix=ACCUMULATOR
// RUN: %python %S/Inputs/replace.py %s "arith.muli %arg4, %c16_i32" "arith.muli %arg4, %c8_i32" > %t.STEP
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=295,479,297,273 program-grid=2,2,1" %t.STEP 2>&1 | %FileCheck %s --check-prefix=STEP
// RUN: %python %S/Inputs/replace.py %s "dense<19>" "dense<15>" > %t.LAST
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=295,479,297,273 program-grid=2,2,1" %t.LAST 2>&1 | %FileCheck %s --check-prefix=LAST

// CHECK-LABEL: gpu.func @tiled_dot_loop_kernel
// CHECK-SAME: vrc.gather_proven
// CHECK-SAME: vrc.triton_program_grid = array<i32: 2, 2, 1>
// CHECK-DAG: 32 : i32
// CHECK-DAG: 19 : i32
// CHECK-DAG: scf.if
// CHECK-DAG: scf.while
// CHECK-NOT: arith.muli
// ACCUMULATOR: must yield the contraction of its carried accumulator
// STEP: consistent matrix view
// LAST: partial inner tile in the last loop iteration

module {
  tt.func public @tiled_dot_loop_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>) attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<21> : tensor<8x1xi32>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
    %cst_1 = arith.constant dense<23> : tensor<1x16xi32>
    %cst_2 = arith.constant dense<19> : tensor<16x1xi32>
    %cst_3 = arith.constant dense<19> : tensor<1x16xi32>
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<8x16xf32>
    %cst_5 = arith.constant dense<23> : tensor<8x1xi32>
    %cst_6 = arith.constant dense<21> : tensor<1x16xi32>
    %cst_7 = arith.constant dense<13> : tensor<8x1xi32>
    %c16_i32 = arith.constant 16 : i32
    %c8_i32 = arith.constant 8 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c8_i32 : i32
    %2 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %3 = tt.splat %1 : i32 -> tensor<8xi32>
    %4 = arith.addi %3, %2 : tensor<8xi32>
    %5 = tt.expand_dims %4 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %6 = tt.get_program_id y : i32
    %7 = arith.muli %6, %c16_i32 : i32
    %8 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %9 = tt.splat %7 : i32 -> tensor<16xi32>
    %10 = arith.addi %9, %8 : tensor<16xi32>
    %11 = tt.expand_dims %10 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %12 = arith.cmpi slt, %5, %cst_7 : tensor<8x1xi32>
    %13 = arith.cmpi slt, %11, %cst_6 : tensor<1x16xi32>
    %14 = tt.broadcast %12 : tensor<8x1xi1> -> tensor<8x16xi1>
    %15 = tt.broadcast %13 : tensor<1x16xi1> -> tensor<8x16xi1>
    %16 = arith.andi %14, %15 : tensor<8x16xi1>
    %17 = arith.muli %5, %cst_5 : tensor<8x1xi32>
    %18 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %19 = tt.addptr %18, %17 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %20 = tt.broadcast %19 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %21 = tt.broadcast %11 : tensor<1x16xi32> -> tensor<8x16xi32>
    %22 = tt.addptr %20, %21 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    %23 = tt.load %22, %16, %cst_4 : tensor<8x16x!tt.ptr<f32>>
    %24 = scf.for %arg4 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg5 = %23) -> (tensor<8x16xf32>)  : i32 {
      %30 = arith.muli %arg4, %c16_i32 : i32
      %31 = tt.splat %30 : i32 -> tensor<16xi32>
      %32 = arith.addi %31, %8 : tensor<16xi32>
      %33 = tt.expand_dims %32 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
      %34 = arith.cmpi slt, %33, %cst_3 : tensor<1x16xi32>
      %35 = tt.broadcast %34 : tensor<1x16xi1> -> tensor<8x16xi1>
      %36 = arith.andi %14, %35 : tensor<8x16xi1>
      %37 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
      %38 = tt.addptr %37, %17 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
      %39 = tt.broadcast %38 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
      %40 = tt.broadcast %33 : tensor<1x16xi32> -> tensor<8x16xi32>
      %41 = tt.addptr %39, %40 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
      %42 = tt.load %41, %36, %cst_4 : tensor<8x16x!tt.ptr<f32>>
      %43 = tt.expand_dims %32 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
      %44 = arith.cmpi slt, %43, %cst_2 : tensor<16x1xi32>
      %45 = tt.broadcast %44 : tensor<16x1xi1> -> tensor<16x16xi1>
      %46 = tt.broadcast %13 : tensor<1x16xi1> -> tensor<16x16xi1>
      %47 = arith.andi %45, %46 : tensor<16x16xi1>
      %48 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
      %49 = tt.addptr %48, %43 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
      %50 = arith.muli %11, %cst_1 : tensor<1x16xi32>
      %51 = tt.broadcast %49 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x16x!tt.ptr<f32>>
      %52 = tt.broadcast %50 : tensor<1x16xi32> -> tensor<16x16xi32>
      %53 = tt.addptr %51, %52 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
      %54 = tt.load %53, %47, %cst_0 : tensor<16x16x!tt.ptr<f32>>
      %55 = tt.dot %42, %54, %arg5 : tensor<8x16xf32> * tensor<16x16xf32> -> tensor<8x16xf32>
      scf.yield %55 : tensor<8x16xf32>
    }
    %25 = arith.muli %5, %cst : tensor<8x1xi32>
    %26 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %27 = tt.addptr %26, %25 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %28 = tt.broadcast %27 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %29 = tt.addptr %28, %21 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    tt.store %29, %24, %16 : tensor<8x16x!tt.ptr<f32>>
    tt.return
  }
}
