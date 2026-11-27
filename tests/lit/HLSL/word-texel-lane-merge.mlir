// RUN: %vrc-opt --vrc-prove-synthesized-gather-kernels --vrc-lower-gather-device %s | %vrc-translate --emit-fragment-hlsl - | %FileCheck %s

// With four words per texel a conditional on a condition that differs
// between the lanes merges its results per lane. The merge must not rest on
// `all()` of the condition: D3DCompile (FXC) folds `all(found >= 4u)` with
// `found = big ? 4u : (positive ? 3u : 0u)` into one component (`big.x`), so
// a `!all(c)`-guarded else region lost the else value of the other lanes.
// A region without a loop runs for all four lanes and its lanes select;
// a region with a loop is skipped only when no lane takes it, through `any`.

// CHECK-LABEL: float4 frag(
// CHECK-NOT: all(
// The loop-free conditional: both regions unconditionally, then the select.
// CHECK: bool4 [[FOUR:v[0-9]+]] = ([[FOUND:v[0-9]+]] >= ((uint4)
// CHECK-NEXT: precise float4 [[MERGED:v[0-9]+]] = ((float4)0);
// CHECK-NEXT: {
// CHECK: [[MERGED]] = [[SUM:v[0-9]+]];
// CHECK-NEXT: }
// CHECK-NEXT: precise float4 [[OTHER:e[0-9]+]] = ((float4)0);
// CHECK-NEXT: {
// CHECK-NEXT: [[OTHER]] = [[VALUE:v[0-9]+]];
// CHECK-NEXT: }
// CHECK-NEXT: [[MERGED]] = ([[FOUR]] ? [[MERGED]] : [[OTHER]]);
// The conditional around a loop: each region runs when some lane takes it.
// CHECK: if (any([[POSITIVE:v[0-9]+]])) {
// CHECK: while (true) {
// CHECK: if (any(![[POSITIVE]])) {
// CHECK: = ([[POSITIVE]] ? v{{[0-9]+}} : e{{[0-9]+}});
// CHECK-NOT: all(
// CHECK: return asfloat(_vrc_out);

gpu.module @synthesized {
  gpu.func @lane_merge(%value: memref<1024xf32>, %out: memref<1024xf32>, %rounds: i32) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 1024, 1, 1>, vrc.argument_bounds = [{index = 2 : i32, max = 8 : i32, min = 0 : i32}], vrc.kernel_id = 7 : i32, vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.texel_format = "rgba32_float", vrc.words = 1024 : i32} {
    %x = gpu.global_id x
    %i = arith.index_cast %x : index to i32
    %zero = arith.constant 0.0 : f32
    %two = arith.constant 2.0 : f32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %v = memref.load %value[%x] : memref<1024xf32>
    %positive = arith.cmpf ogt, %v, %zero : f32
    %big = arith.cmpf ogt, %v, %two : f32
    %low = arith.select %positive, %c3, %c0 : i32
    %found = arith.select %big, %c4, %low : i32
    %four = arith.cmpi uge, %found, %c4 : i32
    %merged = scf.if %four -> (f32) {
      %sum = arith.addf %v, %two : f32
      scf.yield %sum : f32
    } else {
      scf.yield %v : f32
    }
    // A run-time number of rounds keeps the loop rolled.
    %looped = scf.if %positive -> (f32) {
      %k, %total = scf.while (%n = %c0, %acc = %merged) : (i32, f32) -> (i32, f32) {
        %more = arith.cmpi ult, %n, %rounds : i32
        scf.condition(%more) %n, %acc : i32, f32
      } do {
      ^bb0(%m: i32, %partial: f32):
        %next_acc = arith.addf %partial, %two : f32
        %next = arith.addi %m, %c1 : i32
        scf.yield %next, %next_acc : i32, f32
      }
      scf.yield %total : f32
    } else {
      scf.yield %merged : f32
    }
    memref.store %looped, %out[%x] : memref<1024xf32>
    gpu.return
  }
}
