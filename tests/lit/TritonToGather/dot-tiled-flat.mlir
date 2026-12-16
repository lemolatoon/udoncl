// REQUIRES: triton
// RUN: %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=215,311,297,273 program-grid=4,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s
// RUN: %python %S/Inputs/replace.py %s "arith.remsi" "arith.divsi" > %t.TILE
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=215,311,297,273 program-grid=4,1,1" %t.TILE 2>&1 | %FileCheck %s --check-prefix=TILE
// RUN: %python %S/Inputs/replace.py %s "tt.store %53, %48, %40" "tt.store %53, %48" > %t.MASK
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=215,311,297,273 program-grid=4,1,1" %t.MASK 2>&1 | %FileCheck %s --check-prefix=MASK
// RUN: %python %S/Inputs/replace.py %s "dense<0.000000e+00>" "dense<1.000000e+00>" > %t.PADDING
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=215,311,297,273 program-grid=4,1,1" %t.PADDING 2>&1 | %FileCheck %s --check-prefix=PADDING

// CHECK-LABEL: gpu.func @tiled_dot_kernel
// CHECK-SAME: vrc.gather_proven
// CHECK-SAME: vrc.triton_program_grid = array<i32: 4, 1, 1>
// CHECK-DAG: scf.if
// CHECK-DAG: scf.while
// CHECK-NOT: arith.muli
// TILE: writes an output tile more than once
// MASK: store mask
// PADDING: positive FP32 zero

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
    %c2_i32 = arith.constant 2 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.divsi %0, %c2_i32 : i32
    %2 = arith.remsi %0, %c2_i32 : i32
    %3 = arith.muli %1, %c8_i32 : i32
    %4 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %5 = tt.splat %3 : i32 -> tensor<8xi32>
    %6 = arith.addi %5, %4 : tensor<8xi32>
    %7 = tt.expand_dims %6 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %8 = arith.muli %2, %c16_i32 : i32
    %9 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %10 = tt.splat %8 : i32 -> tensor<16xi32>
    %11 = arith.addi %10, %9 : tensor<16xi32>
    %12 = tt.expand_dims %11 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %13 = arith.cmpi slt, %7, %cst_8 : tensor<8x1xi32>
    %14 = tt.expand_dims %9 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %15 = arith.cmpi slt, %14, %cst_7 : tensor<1x16xi32>
    %16 = tt.broadcast %13 : tensor<8x1xi1> -> tensor<8x16xi1>
    %17 = tt.broadcast %15 : tensor<1x16xi1> -> tensor<8x16xi1>
    %18 = arith.andi %16, %17 : tensor<8x16xi1>
    %19 = arith.muli %7, %cst_6 : tensor<8x1xi32>
    %20 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %21 = tt.addptr %20, %19 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %22 = tt.broadcast %21 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %23 = tt.broadcast %14 : tensor<1x16xi32> -> tensor<8x16xi32>
    %24 = tt.addptr %22, %23 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    %25 = tt.load %24, %18, %cst_5 : tensor<8x16x!tt.ptr<f32>>
    %26 = tt.expand_dims %9 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %27 = arith.cmpi slt, %26, %cst_4 : tensor<16x1xi32>
    %28 = arith.cmpi slt, %12, %cst_3 : tensor<1x16xi32>
    %29 = tt.broadcast %27 : tensor<16x1xi1> -> tensor<16x16xi1>
    %30 = tt.broadcast %28 : tensor<1x16xi1> -> tensor<16x16xi1>
    %31 = arith.andi %29, %30 : tensor<16x16xi1>
    %32 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %33 = tt.addptr %32, %26 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %34 = arith.muli %12, %cst_2 : tensor<1x16xi32>
    %35 = tt.broadcast %33 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x16x!tt.ptr<f32>>
    %36 = tt.broadcast %34 : tensor<1x16xi32> -> tensor<16x16xi32>
    %37 = tt.addptr %35, %36 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    %38 = tt.load %37, %31, %cst_1 : tensor<16x16x!tt.ptr<f32>>
    %39 = tt.broadcast %28 : tensor<1x16xi1> -> tensor<8x16xi1>
    %40 = arith.andi %16, %39 : tensor<8x16xi1>
    %41 = arith.muli %7, %cst_0 : tensor<8x1xi32>
    %42 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %43 = tt.addptr %42, %41 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %44 = tt.broadcast %43 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %45 = tt.broadcast %12 : tensor<1x16xi32> -> tensor<8x16xi32>
    %46 = tt.addptr %44, %45 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    %47 = tt.load %46, %40, %cst_5 : tensor<8x16x!tt.ptr<f32>>
    %48 = tt.dot %25, %38, %47 : tensor<8x16xf32> * tensor<16x16xf32> -> tensor<8x16xf32>
    %49 = arith.muli %7, %cst : tensor<8x1xi32>
    %50 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>>
    %51 = tt.addptr %50, %49 : tensor<8x1x!tt.ptr<f32>>, tensor<8x1xi32>
    %52 = tt.broadcast %51 : tensor<8x1x!tt.ptr<f32>> -> tensor<8x16x!tt.ptr<f32>>
    %53 = tt.addptr %52, %45 : tensor<8x16x!tt.ptr<f32>>, tensor<8x16xi32>
    tt.store %53, %48, %40 : tensor<8x16x!tt.ptr<f32>>
    tt.return
  }
}
