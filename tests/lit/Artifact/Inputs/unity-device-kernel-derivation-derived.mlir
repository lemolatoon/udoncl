
module attributes {udoncl.program = "derived_device_kernels"} {
func.func private @__vrc_opencl_dispatch_udondnn_large_op_tensor(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, f32) -> i32
func.func @scale() attributes {udoncl.export} {
  %a_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 0 : i32, texture_id = 1 : i32}> : () -> !vrc.buffer
  %a = builtin.unrealized_conversion_cast %a_buffer : !vrc.buffer to i32
  %b_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 1 : i32, texture_id = 2 : i32}> : () -> !vrc.buffer
  %b = builtin.unrealized_conversion_cast %b_buffer : !vrc.buffer to i32
  %c_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 2 : i32, texture_id = 3 : i32}> : () -> !vrc.buffer
  %c = builtin.unrealized_conversion_cast %c_buffer : !vrc.buffer to i32
  %x_buffer = "vrc.assigned_buffer"() <{capacity_bytes = 524288 : i64, format = "rgba8_unorm", resource_id = 3 : i32, texture_id = 4 : i32}> : () -> !vrc.buffer
  %x = builtin.unrealized_conversion_cast %x_buffer : !vrc.buffer to i32
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %count = arith.constant 256 : i32
  %packed_nc = arith.constant 65537 : i32
  %packed_hw = arith.constant 65792 : i32
  %alpha = arith.constant 1.0 : f32
  %beta = arith.constant 0.0 : f32
  %scaled = func.call @__vrc_opencl_dispatch_udondnn_large_op_tensor(%a, %b, %c, %x, %count, %packed_nc, %packed_hw, %packed_nc, %packed_hw, %packed_nc, %packed_hw, %one, %alpha, %alpha, %beta) : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, f32) -> i32
  return
}
}
