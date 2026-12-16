module attributes {udoncl.program = "device_texture_transpose"} {
  gpu.module @kernels {
    gpu.func @fill_words(%bias: memref<1xf32>, %destination: memref<2048xf32>) kernel attributes {
      known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 2048, 1, 1>,
      vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 2048 : i32
    } {
      %i = gpu.global_id x
      %zero = arith.constant 0 : index
      %base = memref.load %bias[%zero] : memref<1xf32>
      %word = arith.index_cast %i : index to i32
      %number = arith.uitofp %word : i32 to f32
      %result = arith.addf %number, %base : f32
      memref.store %result, %destination[%i] : memref<2048xf32>
      gpu.return
    }

    gpu.func @select_words(%source: memref<2048xf32>, %destination: memref<2048xf32>) kernel attributes {
      known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 2048, 1, 1>,
      vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 2048 : i32
    } {
      %i = gpu.global_id x
      %rows = arith.constant 32 : index
      %columns = arith.constant 64 : index
      %row = arith.remui %i, %rows : index
      %column = arith.divui %i, %rows : index
      %start = arith.muli %row, %columns : index
      %address = arith.addi %start, %column : index
      %result = memref.load %source[%address] : memref<2048xf32>
      memref.store %result, %destination[%i] : memref<2048xf32>
      gpu.return
    }

    gpu.func @select_twice(%source: memref<2048xf32>, %destination: memref<2048xf32>) kernel attributes {
      known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 2048, 1, 1>,
      vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 2048 : i32
    } {
      %i = gpu.global_id x
      %rows = arith.constant 32 : index
      %columns = arith.constant 64 : index
      %row = arith.remui %i, %rows : index
      %column = arith.divui %i, %rows : index
      %start = arith.muli %row, %columns : index
      %address = arith.addi %start, %column : index
      %value = memref.load %source[%address] : memref<2048xf32>
      %result = arith.addf %value, %value : f32
      memref.store %result, %destination[%i] : memref<2048xf32>
      gpu.return
    }
  }

  func.func private @__vrc_opencl_dispatch_fill_words(i32, i32) -> i32 attributes {
    vrc.synthesized_dispatch = @kernels::@fill_words
  }

  func.func private @__vrc_opencl_dispatch_select_words(i32, i32) -> i32 attributes {
    vrc.synthesized_dispatch = @kernels::@select_words
  }

  func.func private @__vrc_opencl_dispatch_select_twice(i32, i32) -> i32 attributes {
    vrc.synthesized_dispatch = @kernels::@select_twice
  }

  func.func @run() -> i32 attributes {udoncl.export} {
    %bias = "vrc.assigned_buffer"() <{capacity_bytes = 4 : i64, format = "rgba8_unorm", resource_id = 0 : i32, texture_id = 1 : i32}> : () -> !vrc.buffer
    %temporary = "vrc.assigned_buffer"() <{capacity_bytes = 8192 : i64, format = "rgba8_unorm", resource_id = 1 : i32, texture_id = 2 : i32}> : () -> !vrc.buffer
    %first = "vrc.assigned_buffer"() <{capacity_bytes = 8192 : i64, format = "rgba8_unorm", resource_id = 2 : i32, texture_id = 3 : i32}> : () -> !vrc.buffer
    %second = "vrc.assigned_buffer"() <{capacity_bytes = 8192 : i64, format = "rgba8_unorm", resource_id = 3 : i32, texture_id = 4 : i32}> : () -> !vrc.buffer
    %bias_token = builtin.unrealized_conversion_cast %bias : !vrc.buffer to i32
    %temporary_token = builtin.unrealized_conversion_cast %temporary : !vrc.buffer to i32
    %first_token = builtin.unrealized_conversion_cast %first : !vrc.buffer to i32
    %second_token = builtin.unrealized_conversion_cast %second : !vrc.buffer to i32
    %fill = call @__vrc_opencl_dispatch_fill_words(%bias_token, %temporary_token) : (i32, i32) -> i32
    %select = call @__vrc_opencl_dispatch_select_words(%temporary_token, %first_token) : (i32, i32) -> i32
    %twice = call @__vrc_opencl_dispatch_select_twice(%temporary_token, %second_token) : (i32, i32) -> i32
    return %twice : i32
  }
}
