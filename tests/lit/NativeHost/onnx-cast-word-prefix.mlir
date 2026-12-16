// RUN: %vrc-opt --vrc-describe-unity-device-kernels %s | %FileCheck %s

func.func @cast(%input: !vrc.buffer, %output: !vrc.buffer, %words: i32) {
  %descriptor = vrc.dispatch_desc_create %words
    {kernel_id = 243 : i32, scalar_kinds = ["i32"]}
    : (i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %descriptor(%input, %output) {
    argument_kinds = ["buffer", "buffer", "i32"],
    resource_accesses = ["read", "write"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 16384, 1, 1>,
    kernel_id = 243 : i32, local_size = array<i32: 1, 1, 1>
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// CHECK: buffer_word_limits = [{buffer_arg = 0 : i64, constant_multiplier = 2 : i64, factors = [2]}, {buffer_arg = 1 : i64, factors = [2]}]
// CHECK-SAME: input_words = [32768]
// CHECK-SAME: kernel = "udononnx_cast_i64_f32"
// CHECK-SAME: words = 16384 : i64
