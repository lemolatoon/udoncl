// RUN: %vrc-opt --vrc-describe-unity-device-kernels %s | %FileCheck %s

// CHECK: buffer_word_limits = [
// CHECK-SAME: {buffer_arg = 0 : i64, ceil_divisor = 6 : i64, constant_multiplier = 2 : i64, factors = [5]}
// CHECK-SAME: {buffer_arg = 1 : i64, constant_divisor = 8 : i64, factors = [6, 7]}
// CHECK-SAME: {buffer_arg = 2 : i64, constant_divisor = 32 : i64, factors = [6], scale_factors = [7]}
// CHECK-SAME: {buffer_arg = 3 : i64, constant_divisor = 64 : i64, factors = [6], final_constant_divisor = 4 : i64, scale_factors = [7]}
// CHECK-SAME: {buffer_arg = 4 : i64, factors = [5]}
// CHECK-SAME: kernel = "udononnx_gather_block_quantized_q4"

func.func @gather(%indices: !vrc.buffer, %data: !vrc.buffer, %scales: !vrc.buffer,
                  %zeros: !vrc.buffer, %output: !vrc.buffer, %words: i32,
                  %columns: i32, %rows: i32) {
  %desc = vrc.dispatch_desc_create %words, %columns, %rows {
    kernel_id = 251 : i32, scalar_kinds = ["i32", "i32", "i32"]
  } : (i32, i32, i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %desc(%indices, %data, %scales, %zeros, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "buffer", "buffer", "i32", "i32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 2, 1>,
    kernel_id = 251 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "read", "read", "read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}
