module attributes {udoncl.program = "device_layout_chain"} {
  gpu.module @kernels {
    gpu.func @produce(%src: memref<32xf32>, %out: memref<8xf32>) kernel attributes {
      known_block_size = array<i32: 1, 1, 1>,
      known_grid_size = array<i32: 4, 2, 1>,
      vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 8 : i32
    } {
      %x = gpu.global_id x
      %y = gpu.global_id y
      %width = arith.constant 4 : index
      %base = arith.muli %y, %width : index
      %i = arith.addi %x, %base : index
      %value = memref.load %src[%i] : memref<32xf32>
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
    %a = "vrc.assigned_buffer"() <{capacity_bytes = 128 : i64, format = "rgba8_unorm", resource_id = 0 : i32, texture_id = 1 : i32}> : () -> !vrc.buffer
    %b = "vrc.assigned_buffer"() <{capacity_bytes = 32 : i64, format = "rgba8_unorm", resource_id = 1 : i32, texture_id = 2 : i32}> : () -> !vrc.buffer
    %c = "vrc.assigned_buffer"() <{capacity_bytes = 32 : i64, format = "rgba8_unorm", resource_id = 2 : i32, texture_id = 3 : i32}> : () -> !vrc.buffer
    %ta = builtin.unrealized_conversion_cast %a : !vrc.buffer to i32
    %tb = builtin.unrealized_conversion_cast %b : !vrc.buffer to i32
    %tc = builtin.unrealized_conversion_cast %c : !vrc.buffer to i32
    %first = call @__vrc_opencl_dispatch_produce(%ta, %tc) : (i32, i32) -> i32
    %second = call @__vrc_opencl_dispatch_produce(%tb, %tc) : (i32, i32) -> i32
    return %second : i32
  }
}
