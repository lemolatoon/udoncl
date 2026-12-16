// REQUIRES: triton
// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-triton-to-gather="buffer-sizes=16,32,32 program-grid=2,1,1" --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s

// CHECK: gpu.func @guarded_indirect_gather
// CHECK-SAME: memref<16xf32>
// CHECK-SAME: memref<32xi32>
// CHECK-SAME: memref<32xf32>
// CHECK-SAME: vrc.gather_proven
module {
  tt.func public @guarded_indirect_gather(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<31> : tensor<16xi32>
    %cst_0 = arith.constant dense<-7.000000e+00> : tensor<16xf32>
    %cst_1 = arith.constant dense<16> : tensor<16xi32>
    %cst_2 = arith.constant dense<0> : tensor<16xi32>
    %c16_i32 = arith.constant 16 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %3 = tt.splat %1 : i32 -> tensor<16xi32>
    %4 = arith.addi %3, %2 : tensor<16xi32>
    %5 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %6 = tt.addptr %5, %4 : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %7 = tt.load %6 : tensor<16x!tt.ptr<i32>>
    %8 = arith.cmpi sge, %7, %cst_2 : tensor<16xi32>
    %9 = arith.cmpi slt, %7, %cst_1 : tensor<16xi32>
    %10 = arith.andi %8, %9 : tensor<16xi1>
    %11 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %12 = tt.addptr %11, %7 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %13 = tt.load %12, %10, %cst_0 : tensor<16x!tt.ptr<f32>>
    %14 = arith.subi %cst, %4 : tensor<16xi32>
    %15 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %16 = tt.addptr %15, %14 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %16, %13 : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}

// -----

module {
  tt.func public @guarded_indirect_gather(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<31> : tensor<16xi32>
    %cst_0 = arith.constant dense<-7.000000e+00> : tensor<16xf32>
    %cst_1 = arith.constant dense<16> : tensor<16xi32>
    %cst_2 = arith.constant dense<0> : tensor<16xi32>
    %c16_i32 = arith.constant 16 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %3 = tt.splat %1 : i32 -> tensor<16xi32>
    %4 = arith.addi %3, %2 : tensor<16xi32>
    %5 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %6 = tt.addptr %5, %4 : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %7 = tt.load %6 : tensor<16x!tt.ptr<i32>>
    %8 = arith.cmpi sge, %7, %cst_2 : tensor<16xi32>
    %9 = arith.cmpi slt, %7, %cst_1 : tensor<16xi32>
    %10 = arith.andi %8, %9 : tensor<16xi1>
    %11 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %12 = tt.addptr %11, %7 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    // expected-error @below {{load index for argument 0 has no proven range}}
    %13 = tt.load %12 : tensor<16x!tt.ptr<f32>>
    %14 = arith.subi %cst, %4 : tensor<16xi32>
    %15 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %16 = tt.addptr %15, %14 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %16, %13 : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}

// -----

module {
  tt.func public @guarded_indirect_gather(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<31> : tensor<16xi32>
    %cst_0 = arith.constant dense<-7.000000e+00> : tensor<16xf32>
    %cst_1 = arith.constant dense<16> : tensor<16xi32>
    %cst_2 = arith.constant dense<0> : tensor<16xi32>
    %c16_i32 = arith.constant 16 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c16_i32 : i32
    %2 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %3 = tt.splat %1 : i32 -> tensor<16xi32>
    %4 = arith.addi %3, %2 : tensor<16xi32>
    %5 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %6 = tt.addptr %5, %4 : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %7 = tt.load %6 : tensor<16x!tt.ptr<i32>>
    %8 = arith.cmpi sge, %7, %cst_2 : tensor<16xi32>
    %9 = arith.cmpi slt, %7, %cst_1 : tensor<16xi32>
    %10 = arith.andi %8, %9 : tensor<16xi1>
    %11 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %12 = tt.addptr %11, %7 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %13 = tt.load %12, %10, %cst_0 : tensor<16x!tt.ptr<f32>>
    %14 = arith.andi %cst_2, %4 : tensor<16xi32>
    %15 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %16 = tt.addptr %15, %14 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    // expected-error @below {{requires a contiguous or reversed output store}}
    tt.store %16, %13 : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}
