// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-prove-synthesized-gather-kernels --vrc-check-synthesized-kernel-texture-capacity="buffer-widths=4,4 buffer-heights=1,1" %s

// A shader may use a padded launch when the guard proves that every rounded
// fragment outside the texture would write zero.
module {
  gpu.module @device {
    gpu.func @clipped(%in: memref<4xf32>, %out: memref<8xf32>) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 8, 1, 1>, vrc.gather_logical_output_words = 4 : i32, vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 8 : i32} {
      %x = gpu.global_id x
      %word = arith.index_cast %x : index to i32
      %n = arith.constant 4 : i32
      %live = arith.cmpi ult, %word, %n : i32
      %value = scf.if %live -> (f32) {
        %input = memref.load %in[%x] : memref<4xf32>
        scf.yield %input : f32
      } else {
        %zero = arith.constant 0.0 : f32
        scf.yield %zero : f32
      }
      memref.store %value, %out[%x] : memref<8xf32>
      gpu.return
    }
  }
}

// -----

// The same byte count is insufficient when clipping would change the pitch
// of live values on subsequent rows.
module {
  gpu.module @device {
    // expected-error @below {{cannot clip the padded output of synthesized kernel @different_pitch from pitch 2 to 4}}
    gpu.func @different_pitch(%in: memref<4xf32>, %out: memref<8xf32>) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 2, 4, 1>, vrc.gather_logical_output_words = 4 : i32, vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 8 : i32} {
      %x = gpu.global_id x
      %y = gpu.global_id y
      %two = arith.constant 2 : index
      %row = arith.muli %y, %two : index
      %word = arith.addi %x, %row : index
      %n = arith.constant 4 : index
      %live = arith.cmpi ult, %word, %n : index
      %value = scf.if %live -> (f32) {
        %input = memref.load %in[%word] : memref<4xf32>
        scf.yield %input : f32
      } else {
        %zero = arith.constant 0.0 : f32
        scf.yield %zero : f32
      }
      memref.store %value, %out[%word] : memref<8xf32>
      gpu.return
    }
  }
}

// -----

// A claim cannot excuse clipping live values.
module {
  gpu.module @device {
    // expected-error @below {{synthesized kernel @missing_guard writes 8 words but the Unity buffers are 4x1 textures}}
    gpu.func @missing_guard(%in: memref<4xf32>, %out: memref<8xf32>) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 8, 1, 1>, vrc.gather_logical_output_words = 4 : i32, vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 8 : i32} {
      %x = gpu.global_id x
      %value = arith.constant 1.0 : f32
      memref.store %value, %out[%x] : memref<8xf32>
      gpu.return
    }
  }
}

// -----

// An output can be zero-padded and still have more live values than the
// physical texture can hold.
module {
  gpu.module @device {
    // expected-error @below {{synthesized kernel @undersized writes 5 words but the Unity buffers are 4x1 textures}}
    gpu.func @undersized(%in: memref<5xf32>, %out: memref<8xf32>) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 8, 1, 1>, vrc.gather_logical_output_words = 5 : i32, vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 8 : i32} {
      %x = gpu.global_id x
      %n = arith.constant 5 : index
      %live = arith.cmpi ult, %x, %n : index
      %value = scf.if %live -> (f32) {
        %input = memref.load %in[%x] : memref<5xf32>
        scf.yield %input : f32
      } else {
        %zero = arith.constant 0.0 : f32
        scf.yield %zero : f32
      }
      memref.store %value, %out[%x] : memref<8xf32>
      gpu.return
    }
  }
}
