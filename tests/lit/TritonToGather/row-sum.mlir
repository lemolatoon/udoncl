// REQUIRES: triton
// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-triton-to-gather="buffer-sizes=777,3 program-grid=3,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s
// RUN: not %vrc-opt --split-input-file --vrc-lower-triton-to-gather="buffer-sizes=777,3 program-grid=1,1,1" %s 2>&1 | %FileCheck %s --check-prefix=GRID

// CHECK: gpu.func @row_sum_kernel
// CHECK-SAME: max = 259 : i32
// CHECK-SAME: vrc.gather_proven
// CHECK: scf.while
// CHECK: scf.if
// CHECK: arith.addf
// GRID: row sum program-grid must be [output rows, 1, 1]
module {
  tt.func public @row_sum_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32) attributes {noinline = false} {
    %cst = arith.constant dense<7.000000e+00> : tensor<512xf32>
    %c259_i32 = arith.constant 259 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32>
    %2 = tt.splat %arg2 : i32 -> tensor<512xi32>
    %3 = arith.cmpi slt, %1, %2 : tensor<512xi32>
    %4 = arith.muli %0, %c259_i32 : i32
    %5 = tt.addptr %arg0, %4 : !tt.ptr<f32>, i32
    %6 = tt.splat %5 : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>>
    %7 = tt.addptr %6, %1 : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %8 = tt.load %7, %3, %cst : tensor<512x!tt.ptr<f32>>
    %9 = tt.addptr %arg1, %0 : !tt.ptr<f32>, i32
    %10 = "tt.reduce"(%8) <{axis = 0 : i32}> ({
    ^bb0(%arg3: f32, %arg4: f32):
      %11 = arith.addf %arg3, %arg4 : f32
      tt.reduce.return %11 : f32
    }) : (tensor<512xf32>) -> f32
    tt.store %9, %10 : !tt.ptr<f32>
    tt.return
  }
}

// -----

module {
  tt.func public @row_sum_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32) attributes {noinline = false} {
    %cst = arith.constant dense<7.000000e+00> : tensor<512xf32>
    %c259_i32 = arith.constant 259 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32>
    %2 = tt.splat %arg2 : i32 -> tensor<512xi32>
    %3 = arith.cmpi slt, %1, %2 : tensor<512xi32>
    %4 = arith.muli %0, %c259_i32 : i32
    %5 = tt.addptr %arg0, %4 : !tt.ptr<f32>, i32
    %6 = tt.splat %5 : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>>
    %7 = tt.addptr %6, %1 : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
    %8 = tt.load %7, %3, %cst : tensor<512x!tt.ptr<f32>>
    %9 = tt.addptr %arg1, %0 : !tt.ptr<f32>, i32
    // expected-error @below {{row sum requires plain FP32 addition}}
    %10 = "tt.reduce"(%8) <{axis = 0 : i32}> ({
    ^bb0(%arg3: f32, %arg4: f32):
      %11 = arith.maximumf %arg3, %arg4 : f32
      tt.reduce.return %11 : f32
    }) : (tensor<512xf32>) -> f32
    tt.store %9, %10 : !tt.ptr<f32>
    tt.return
  }
}
