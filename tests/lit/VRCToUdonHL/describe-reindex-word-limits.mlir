// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-describe-unity-device-kernels %s | %FileCheck %s

// The descriptor keeps full shader geometry and describes the active input
// prefixes for Concat and the validated source indexing of Slice.
// CHECK: buffer_word_limits = [
// CHECK-SAME: buffer_arg = 0 : i64
// CHECK-SAME: concat_partition = {inner = 4 : i64, left = 5 : i64, right = 6 : i64, side = "left"}
// CHECK-SAME: buffer_arg = 1 : i64
// CHECK-SAME: concat_partition = {inner = 4 : i64, left = 5 : i64, right = 6 : i64, side = "right"}
// CHECK-SAME: {buffer_arg = 2 : i64, factors = [3]}
// CHECK-SAME: kernel = "udononnx_concat2_f32"

func.func @concat(%left: !vrc.buffer, %right: !vrc.buffer, %output: !vrc.buffer,
                 %words: i32, %inner: i32, %n: i32, %m: i32) {
  %desc = vrc.dispatch_desc_create %words, %inner, %n, %m {
    kernel_id = 241 : i32, scalar_kinds = ["i32", "i32", "i32", "i32"]
  } : (i32, i32, i32, i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %desc(%left, %right, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 2, 1>,
    kernel_id = 241 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// -----

// CHECK: buffer_word_limits = [
// CHECK-SAME: {buffer_arg = 0 : i64, factors = [2], slice_input = {destination_shape = 7 : i64, rank = 3 : i64, source_shape = 4 : i64, starts = 10 : i64, steps = 13 : i64}}
// CHECK-SAME: {buffer_arg = 1 : i64, factors = [2]}
// CHECK-SAME: kernel = "udononnx_slice_f32"

func.func @slice(%input: !vrc.buffer, %output: !vrc.buffer,
                 %words: i32, %rank: i32, %in01: i32, %in23: i32, %in4: i32,
                 %out01: i32, %out23: i32, %out4: i32, %start01: i32,
                 %start23: i32, %start4: i32, %step01: i32, %step23: i32, %step4: i32) {
  %desc = vrc.dispatch_desc_create %words, %rank, %in01, %in23, %in4, %out01, %out23, %out4, %start01, %start23, %start4, %step01, %step23, %step4 {
    kernel_id = 239 : i32,
    scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"]
  } : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %desc(%input, %output) {
    argument_kinds = ["buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 2, 1>,
    kernel_id = 239 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// -----

func.func @slice_past_source(%input: !vrc.buffer, %output: !vrc.buffer) {
  %words = arith.constant 192 : i32
  %rank = arith.constant 3 : i32
  %shape01 = arith.constant 4194305 : i32
  %input23 = arith.constant 4 : i32
  %output23 = arith.constant 3 : i32
  %start23 = arith.constant 2 : i32
  %zeros = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %unit_steps = arith.constant 65537 : i32
  %desc = vrc.dispatch_desc_create %words, %rank, %shape01, %input23, %one, %shape01, %output23, %one, %zeros, %start23, %zeros, %unit_steps, %unit_steps, %one {
    kernel_id = 239 : i32,
    scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"]
  } : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  // expected-error @below {{Device Slice input has invalid coordinates}}
  %event = vrc.dispatch %desc(%input, %output) {
    argument_kinds = ["buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 2, 1>,
    kernel_id = 239 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}
