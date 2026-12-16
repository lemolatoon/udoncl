// REQUIRES: triton
// RUN: %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=24579,3 program-grid=3,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s --check-prefix=DIRECT
// RUN: %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=24579,3 program-grid=3,1,1 reduction-draw-budget=17000 fragment-weight=256" --canonicalize --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s --check-prefix=BUDGET
// RUN: not %vrc-opt --vrc-lower-triton-to-gather="buffer-sizes=24579,3 program-grid=3,1,1 reduction-draw-budget=768 fragment-weight=256" %s 2>&1 | %FileCheck %s --check-prefix=SMALL
// DIRECT: vrc.opencl_reduction_entry
// DIRECT: gpu.func @long_row_sum__udoncl_partial
// DIRECT-SAME: known_grid_size = array<i32: 3, 2, 1>
// DIRECT-SAME: max = 8193 : i32
// DIRECT-SAME: vrc.gather_proven
// DIRECT: arith.constant 7.000000e+00 : f32
// DIRECT: scf.if
// DIRECT: gpu.func @long_row_sum__udoncl_complete
// DIRECT-SAME: known_grid_size = array<i32: 3, 1, 1>
// DIRECT-SAME: vrc.gather_proven
// DIRECT-NOT: gpu.func
// BUDGET: vrc.opencl_reduction_entry
// BUDGET: gpu.func @long_row_sum__udoncl_partial_0
// BUDGET-SAME: vrc.gather_proven
// BUDGET: gpu.func @long_row_sum__udoncl_partial_1
// BUDGET-SAME: vrc.gather_proven
// BUDGET: gpu.func @long_row_sum__udoncl_partial_2
// BUDGET-SAME: vrc.gather_proven
// BUDGET: gpu.func @long_row_sum__udoncl_partial_3
// BUDGET-SAME: vrc.gather_proven
// BUDGET: gpu.func @long_row_sum__udoncl_complete
// BUDGET-SAME: vrc.gather_proven
// BUDGET-NOT: gpu.func
// SMALL: row sum cannot fit the draw budget

module {
  tt.func public @long_row_sum(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32) attributes {noinline = false} {
    %cst = arith.constant dense<7.000000e+00> : tensor<16384xf32>
    %c8193_i32 = arith.constant 8193 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.make_range {end = 16384 : i32, start = 0 : i32} : tensor<16384xi32>
    %2 = tt.splat %arg2 : i32 -> tensor<16384xi32>
    %3 = arith.cmpi slt, %1, %2 : tensor<16384xi32>
    %4 = arith.muli %0, %c8193_i32 : i32
    %5 = tt.addptr %arg0, %4 : !tt.ptr<f32>, i32
    %6 = tt.splat %5 : !tt.ptr<f32> -> tensor<16384x!tt.ptr<f32>>
    %7 = tt.addptr %6, %1 : tensor<16384x!tt.ptr<f32>>, tensor<16384xi32>
    %8 = tt.load %7, %3, %cst : tensor<16384x!tt.ptr<f32>>
    %9 = tt.addptr %arg1, %0 : !tt.ptr<f32>, i32
    %10 = "tt.reduce"(%8) <{axis = 0 : i32}> ({
    ^bb0(%arg3: f32, %arg4: f32):
      %11 = arith.addf %arg3, %arg4 : f32
      tt.reduce.return %11 : f32
    }) : (tensor<16384xf32>) -> f32
    tt.store %9, %10 : !tt.ptr<f32>
    tt.return
  }
}
