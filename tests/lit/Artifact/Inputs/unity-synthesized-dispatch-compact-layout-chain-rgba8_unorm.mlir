module attributes {udoncl.program = "synthesized_dispatch"} {
// Rotary position embedding of a [1, 4, 1, 64] tensor as one synthesized
// gather kernel:
//   out[i] = x[i] * cos[i % 64] + rot(x)[i] * sin[i % 64]
// where rot swaps the two halves of every 64-element row and negates the half
// it moves down. Fragments from `count` on write zero. The unfused form is
// three UdonDNN OpTensor dispatches plus the rotation.
gpu.module @synthesized {
  gpu.func @synthesized_rotary(%x: memref<256xf32>, %cos: memref<64xf32>, %sin: memref<64xf32>, %out: memref<131072xf32>, %count: i32) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 8192, 16, 1>, vrc.argument_bounds = [{index = 4 : i32, max = 256 : i32, min = 0 : i32}], vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 131072 : i32} {
    %gx = gpu.global_id x
    %gy = gpu.global_id y
    %width = arith.constant 8192 : index
    %row = arith.muli %gy, %width : index
    %linear = arith.addi %gx, %row : index
    %i = arith.index_cast %linear : index to i32
    %live = arith.cmpi ult, %i, %count : i32
    %value = scf.if %live -> (f32) {
      %c32 = arith.constant 32 : i32
      %c64 = arith.constant 64 : i32
      %column = arith.remui %i, %c64 : i32
      %line = arith.divui %i, %c64 : i32
      %base = arith.muli %line, %c64 : i32
      %low = arith.cmpi ult, %column, %c32 : i32
      %partner = scf.if %low -> (i32) {
        %up = arith.addi %column, %c32 : i32
        scf.yield %up : i32
      } else {
        %down = arith.subi %column, %c32 : i32
        scf.yield %down : i32
      }
      %source = arith.addi %base, %partner : i32
      %source_index = arith.index_cast %source : i32 to index
      %column_index = arith.index_cast %column : i32 to index
      %direct = memref.load %x[%linear] : memref<256xf32>
      %moved = memref.load %x[%source_index] : memref<256xf32>
      %negated = arith.negf %moved : f32
      %rotated = arith.select %low, %negated, %moved : f32
      %c = memref.load %cos[%column_index] : memref<64xf32>
      %s = memref.load %sin[%column_index] : memref<64xf32>
      %kept = arith.mulf %direct, %c : f32
      %crossed = arith.mulf %rotated, %s : f32
      %sum = arith.addf %kept, %crossed : f32
      scf.yield %sum : f32
    } else {
      %zero = arith.constant 0.0 : f32
      scf.yield %zero : f32
    }
    memref.store %value, %out[%linear] : memref<131072xf32>
    gpu.return
  }
}
// Host half of the generated kernel channel test. unity_synthesized_dispatch.py
// appends it to synthesized_rotary.mlir, whose gpu.module @synthesized carries
// the kernel that @__vrc_opencl_dispatch_rotary names. The Host scales a
// tensor with the UdonDNN OpTensor library kernel and then rotates the result
// with the synthesized kernel. Its Device buffers are compiler-assigned
// textures (vrc.assigned_buffer) whose tokens the dispatches take, and the
// test wraps the module in the program attribute UDONCL_PROGRAM sets, so no
// config is needed.
func.func private @__vrc_opencl_dispatch_udondnn_large_op_tensor(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, f32) -> i32
func.func private @__vrc_opencl_dispatch_rotary(i32, i32, i32, i32, i32) -> i32 attributes {
  vrc.synthesized_dispatch = @synthesized::@synthesized_rotary
}
func.func @rotate() attributes {udoncl.export} {
  %a_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 0 : i32, texture_id = 1 : i32}> : () -> !vrc.buffer
  %a = builtin.unrealized_conversion_cast %a_buffer : !vrc.buffer to i32
  %b_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 1 : i32, texture_id = 2 : i32}> : () -> !vrc.buffer
  %b = builtin.unrealized_conversion_cast %b_buffer : !vrc.buffer to i32
  %c_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 2 : i32, texture_id = 3 : i32}> : () -> !vrc.buffer
  %c = builtin.unrealized_conversion_cast %c_buffer : !vrc.buffer to i32
  %x_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 3 : i32, texture_id = 4 : i32}> : () -> !vrc.buffer
  %x = builtin.unrealized_conversion_cast %x_buffer : !vrc.buffer to i32
  %cos_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 4 : i32, texture_id = 5 : i32}> : () -> !vrc.buffer
  %cos = builtin.unrealized_conversion_cast %cos_buffer : !vrc.buffer to i32
  %sin_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 5 : i32, texture_id = 6 : i32}> : () -> !vrc.buffer
  %sin = builtin.unrealized_conversion_cast %sin_buffer : !vrc.buffer to i32
  %out_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 6 : i32, texture_id = 7 : i32}> : () -> !vrc.buffer
  %out = builtin.unrealized_conversion_cast %out_buffer : !vrc.buffer to i32
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %count = arith.constant 256 : i32
  %packed_nc = arith.constant 65537 : i32
  %packed_hw = arith.constant 65792 : i32
  %alpha = arith.constant 1.0 : f32
  %beta = arith.constant 0.0 : f32
  %scaled = func.call @__vrc_opencl_dispatch_udondnn_large_op_tensor(%a, %b, %c, %x, %count, %packed_nc, %packed_hw, %packed_nc, %packed_hw, %packed_nc, %packed_hw, %one, %alpha, %alpha, %beta) : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, f32) -> i32
  %rotated = func.call @__vrc_opencl_dispatch_rotary(%x, %cos, %sin, %out, %count) : (i32, i32, i32, i32, i32) -> i32
  return
}
  gpu.module @kernels {
    gpu.func @produce(%src: memref<8xf32>, %out: memref<8xf32>) kernel attributes {
      known_block_size = array<i32: 1, 1, 1>,
      known_grid_size = array<i32: 4, 2, 1>,
      vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 8 : i32
    } {
      %x = gpu.global_id x
      %y = gpu.global_id y
      %width = arith.constant 4 : index
      %base = arith.muli %y, %width : index
      %i = arith.addi %x, %base : index
      %value = memref.load %src[%i] : memref<8xf32>
      memref.store %value, %out[%i] : memref<8xf32>
      gpu.return
    }

    gpu.func @consume(%src: memref<8xf32>, %out: memref<8xf32>) kernel attributes {
      known_block_size = array<i32: 1, 1, 1>,
      known_grid_size = array<i32: 8, 1, 1>,
      vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 8 : i32
    } {
      %x = gpu.global_id x
      %value = memref.load %src[%x] : memref<8xf32>
      memref.store %value, %out[%x] : memref<8xf32>
      gpu.return
    }
  }

  func.func private @__vrc_opencl_dispatch_produce(i32, i32) -> i32 attributes {
    vrc.synthesized_dispatch = @kernels::@produce
  }

  func.func private @__vrc_opencl_dispatch_consume(i32, i32) -> i32 attributes {
    vrc.synthesized_dispatch = @kernels::@consume
  }

  func.func @run() -> i32 attributes {udoncl.export} {
    %a = "vrc.assigned_buffer"() <{capacity_bytes = 36 : i64, format = "rgba8_unorm", resource_id = 7 : i32, texture_id = 8 : i32}> : () -> !vrc.buffer
    %b = "vrc.assigned_buffer"() <{capacity_bytes = 32 : i64, format = "rgba8_unorm", resource_id = 8 : i32, texture_id = 9 : i32}> : () -> !vrc.buffer
    %c = "vrc.assigned_buffer"() <{capacity_bytes = 40 : i64, format = "rgba8_unorm", resource_id = 9 : i32, texture_id = 10 : i32}> : () -> !vrc.buffer
    %ta = builtin.unrealized_conversion_cast %a : !vrc.buffer to i32
    %tb = builtin.unrealized_conversion_cast %b : !vrc.buffer to i32
    %tc = builtin.unrealized_conversion_cast %c : !vrc.buffer to i32
    %first = call @__vrc_opencl_dispatch_produce(%ta, %tb) : (i32, i32) -> i32
    %second = call @__vrc_opencl_dispatch_consume(%tb, %tc) : (i32, i32) -> i32
    %third = call @__vrc_opencl_dispatch_produce(%ta, %tc) : (i32, i32) -> i32
    return %third : i32
  }
}
