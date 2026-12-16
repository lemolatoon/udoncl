// REQUIRES: triton
// RUN: %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=512,512,512 program-grid=2,1,1" --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s

// A skipped store leaves its output word intact, including in the partial
// final program. Inactive reads use the corresponding fallback values.

// CHECK: gpu.func @add_masked_kernel
// CHECK-SAME: vrc.gather_proven
// CHECK-SAME: vrc.output_granule = 1 : i32
// CHECK: arith.constant 7.000000e+00 : f32
// CHECK: scf.if
// CHECK: memref.load %arg0
// CHECK: scf.if
// CHECK: memref.load %arg1
// CHECK: scf.if
// CHECK: memref.store {{.*}}, %arg2

module {
  tt.func public @add_masked_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32) attributes {noinline = false} {
    %cst = arith.constant dense<2> : tensor<256xi32>
    %cst_0 = arith.constant dense<7> : tensor<256xi32>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<256xf32>
    %cst_2 = arith.constant dense<7.000000e+00> : tensor<256xf32>
    %cst_3 = arith.constant dense<1> : tensor<256xi32>
    %cst_4 = arith.constant dense<3> : tensor<256xi32>
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %3 = tt.splat %1 : i32 -> tensor<256xi32>
    %4 = arith.addi %3, %2 : tensor<256xi32>
    %5 = tt.splat %arg3 : i32 -> tensor<256xi32>
    %6 = arith.cmpi slt, %4, %5 : tensor<256xi32>
    %7 = arith.andi %4, %cst_4 : tensor<256xi32>
    %8 = arith.cmpi ne, %7, %cst_3 : tensor<256xi32>
    %9 = arith.andi %6, %8 : tensor<256xi1>
    %10 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %11 = tt.addptr %10, %4 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %12 = tt.load %11, %9, %cst_2 : tensor<256x!tt.ptr<f32>>
    %13 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %14 = tt.addptr %13, %4 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %15 = tt.load %14, %6, %cst_1 : tensor<256x!tt.ptr<f32>>
    %16 = arith.andi %4, %cst_0 : tensor<256xi32>
    %17 = arith.cmpi ne, %16, %cst : tensor<256xi32>
    %18 = arith.andi %6, %17 : tensor<256xi1>
    %19 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %20 = tt.addptr %19, %4 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %21 = arith.addf %12, %15 : tensor<256xf32>
    tt.store %20, %21, %18 : tensor<256x!tt.ptr<f32>>
    tt.return
  }
}
