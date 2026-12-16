// RUN: %vrc-opt --vrc-describe-unity-device-kernels %s | %FileCheck %s

// RMSNorm writes the full partials surface and consumes it in its second
// pass. Only the data and affine weight have shorter logical prefixes.
// CHECK: buffer_word_limits = [
// CHECK-SAME: {buffer_arg = 0 : i64, factors = [2]}
// CHECK-SAME: kernel = "udonaten_arena_rms_norm_reduce"
// CHECK-SAME: buffer_word_limits = [
// CHECK-SAME: {buffer_arg = 0 : i64, factors = [4]}
// CHECK-SAME: {buffer_arg = 2 : i64, factors = [5]}
// CHECK-SAME: {buffer_arg = 3 : i64, factors = [4]}
// CHECK-SAME: kernel = "udonaten_arena_rms_norm_finalize"

func.func @rms_norm(%input: !vrc.buffer, %partials: !vrc.buffer,
                    %weight: !vrc.buffer, %output: !vrc.buffer,
                    %words: i32, %row: i32, %epsilon: f32) {
  %weighted = arith.constant 1 : i32
  %reduce = vrc.dispatch_desc_create %words, %row {
    kernel_id = 217 : i32, scalar_kinds = ["i32", "i32"]
  } : (i32, i32) -> !vrc.dispatch_desc
  %partial_event = vrc.dispatch %reduce(%input, %partials) {
    argument_kinds = ["buffer", "buffer", "i32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 2, 1>,
    kernel_id = 217 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  %finalize = vrc.dispatch_desc_create %words, %row, %epsilon, %weighted {
    kernel_id = 218 : i32, scalar_kinds = ["i32", "i32", "f32", "i32"]
  } : (i32, i32, f32, i32) -> !vrc.dispatch_desc
  %done = vrc.dispatch %finalize(%input, %partials, %weight, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "buffer", "i32", "i32", "f32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 2, 1>,
    kernel_id = 218 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "read", "read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}
