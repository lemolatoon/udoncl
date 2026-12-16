// REQUIRES: triton
// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-triton-to-gather="buffer-sizes=2048,32 program-grid=32,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s
// RUN: not %vrc-opt --split-input-file --vrc-lower-triton-to-gather="buffer-sizes=2047,32 program-grid=32,1,1" %s 2>&1 | %FileCheck %s --check-prefix=CAPACITY

// RUN: not %vrc-opt --split-input-file --vrc-lower-triton-to-gather="buffer-sizes=2048,32 program-grid=1,1,1" %s 2>&1 | %FileCheck %s --check-prefix=GRID

// CHECK: gpu.func @row_square_sum_kernel
// CHECK-SAME: vrc.gather_proven
// CHECK: scf.while
// CHECK: arith.mulf
// CHECK: arith.addf
// GRID: row sum program-grid must be [output rows, 1, 1]
// CAPACITY: unmasked row sum requires input capacity for every lane
module {
  tt.func public @row_square_sum_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) attributes {noinline = false} {
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c64_i32 : i32
    %2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %3 = tt.splat %1 : i32 -> tensor<64xi32>
    %4 = arith.addi %3, %2 : tensor<64xi32>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %6 = tt.addptr %5, %4 : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %7 = tt.load %6 : tensor<64x!tt.ptr<f32>>
    %8 = tt.addptr %arg1, %0 : !tt.ptr<f32>, i32
    %9 = arith.mulf %7, %7 : tensor<64xf32>
    %10 = "tt.reduce"(%9) <{axis = 0 : i32}> ({
    ^bb0(%arg2: f32, %arg3: f32):
      %11 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %11 : f32
    }) : (tensor<64xf32>) -> f32
    tt.store %8, %10 : !tt.ptr<f32>
    tt.return
  }
}

// -----

module {
  tt.func public @row_square_sum_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) attributes {noinline = false} {
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c64_i32 : i32
    %2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %3 = tt.splat %1 : i32 -> tensor<64xi32>
    %4 = arith.addi %3, %2 : tensor<64xi32>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %6 = tt.addptr %5, %4 : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %7 = tt.load %6 : tensor<64x!tt.ptr<f32>>
    %8 = tt.addptr %arg1, %0 : !tt.ptr<f32>, i32
    %9 = arith.mulf %7, %7 : tensor<64xf32>
    // expected-error @below {{row sum requires plain FP32 addition}}
    %10 = "tt.reduce"(%9) <{axis = 0 : i32}> ({
    ^bb0(%arg2: f32, %arg3: f32):
      %11 = arith.maximumf %arg2, %arg3 : f32
      tt.reduce.return %11 : f32
    }) : (tensor<64xf32>) -> f32
    tt.store %8, %10 : !tt.ptr<f32>
    tt.return
  }
}
