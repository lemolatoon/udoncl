module attributes {udoncl.program = "broadcast_partition"} {
    gpu.module @synthesized {
      gpu.func @broadcast(%full: memref<32768xf32>, %row: memref<8192xf32>, %channel: memref<4xf32>, %out: memref<32768xf32>) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 8192, 4, 1>, vrc.fragment_cost = {loads = 3 : i64}, vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 32768 : i32} {
        %x = gpu.global_id x
        %y = gpu.global_id y
        %width = arith.constant 8192 : index
        %rowStart = arith.muli %y, %width : index
        %index = arith.addi %x, %rowStart : index
        %last = arith.constant 8191 : index
        %mirror = arith.subi %last, %x : index
        %flipped = arith.addi %rowStart, %mirror : index
        %a = memref.load %full[%flipped] : memref<32768xf32>
        %b = memref.load %row[%x] : memref<8192xf32>
        %c = memref.load %channel[%y] : memref<4xf32>
        %product = arith.mulf %a, %b : f32
        %sum = arith.addf %product, %c : f32
        memref.store %sum, %out[%index] : memref<32768xf32>
        gpu.return
      }
    }

  func.func private @__vrc_opencl_dispatch_broadcast(i32, i32, i32, i32) -> i32 attributes {vrc.synthesized_dispatch = @synthesized::@broadcast}
  func.func private @__vrc_opencl_await(i32) -> i32
  func.func @run() -> i32 attributes {udoncl.export} {
    %b1 = "vrc.assigned_buffer"() {resource_id = 1 : i32, texture_id = 1 : i32, capacity_bytes = 131072 : i64, format = "rgba8_unorm"} : () -> !vrc.buffer
    %t1 = builtin.unrealized_conversion_cast %b1 : !vrc.buffer to i32
    %b2 = "vrc.assigned_buffer"() {resource_id = 2 : i32, texture_id = 2 : i32, capacity_bytes = 32768 : i64, format = "rgba8_unorm"} : () -> !vrc.buffer
    %t2 = builtin.unrealized_conversion_cast %b2 : !vrc.buffer to i32
    %b3 = "vrc.assigned_buffer"() {resource_id = 3 : i32, texture_id = 3 : i32, capacity_bytes = 16 : i64, format = "rgba8_unorm"} : () -> !vrc.buffer
    %t3 = builtin.unrealized_conversion_cast %b3 : !vrc.buffer to i32
    %b4 = "vrc.assigned_buffer"() {resource_id = 4 : i32, texture_id = 4 : i32, capacity_bytes = 131072 : i64, format = "rgba8_unorm"} : () -> !vrc.buffer
    %t4 = builtin.unrealized_conversion_cast %b4 : !vrc.buffer to i32
    %event = call @__vrc_opencl_dispatch_broadcast(%t1, %t2, %t3, %t4) : (i32, i32, i32, i32) -> i32
    %status = call @__vrc_opencl_await(%event) : (i32) -> i32
    return %status : i32
  }
}
