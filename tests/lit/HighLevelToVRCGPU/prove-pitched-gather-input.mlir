// RUN: %vrc-opt --vrc-prove-synthesized-gather-kernels --vrc-lower-gather-device %s | %FileCheck %s

// A bounded tensor's pitch can be smaller than its allocation envelope.
// Keep the actual read footprint only when every load fits that pitch.
// CHECK: vrc.pitched_input_bounds = [{buffer_arg = 0 : i64, extent_arg = 2 : i64, pitch_arg = 3 : i64, words_per_pitch = 32 : i64}]
// CHECK-NOT: vrc.pitched_input_bounds

gpu.module @pitched {
  gpu.func @guarded(%source: memref<288xf32>, %output: memref<256xf32>, %size: i32, %pitch: i32) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 256, 1, 1>, vrc.kernel_id = 10 : i32, vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 256 : i32} {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %four = arith.constant 4 : i32
    %eight = arith.constant 8 : i32
    %nine = arith.constant 9 : i32
    %thirtyTwo = arith.constant 32 : i32
    %zeroF = arith.constant 0.0 : f32
    %id = gpu.global_id x
    %word = arith.index_cast %id : index to i32
    %row = arith.divui %word, %four : i32
    %outer = arith.divui %word, %thirtyTwo : i32
    %slot = arith.remui %row, %nine : i32
    %lane = arith.remui %word, %four : i32
    %extent = arith.minui %size, %eight : i32
    %withinPitch = arith.minui %pitch, %nine : i32
    %hasPitch = arith.cmpi ugt, %withinPitch, %zero : i32
    %stride = arith.select %hasPitch, %withinPitch, %one : i32
    %active = arith.cmpi ult, %slot, %extent : i32
    %value = scf.if %active -> f32 {
      %group = arith.muli %outer, %stride : i32
      %sourceRow = arith.addi %group, %slot : i32
      %first = arith.muli %sourceRow, %four : i32
      %sourceWord = arith.addi %first, %lane : i32
      %index = arith.index_cast %sourceWord : i32 to index
      %sample = memref.load %source[%index] : memref<288xf32>
      scf.yield %sample : f32
    } else {
      scf.yield %zeroF : f32
    }
    memref.store %value, %output[%id] : memref<256xf32>
    gpu.return
  }

  gpu.func @fixed(%source: memref<288xf32>, %output: memref<256xf32>, %size: i32, %pitch: i32) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 256, 1, 1>, vrc.kernel_id = 11 : i32, vrc.pitched_input_bounds = [{buffer_arg = 0 : i64, extent_arg = 2 : i64, pitch_arg = 3 : i64, words_per_pitch = 1 : i64}], vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 256 : i32} {
    %id = gpu.global_id x
    %last = arith.constant 287 : index
    %sample = memref.load %source[%last] : memref<288xf32>
    memref.store %sample, %output[%id] : memref<256xf32>
    gpu.return
  }
}
