// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-describe-unity-device-kernels %s | %FileCheck %s

func.func @transpose_3x2(%input: !vrc.buffer, %output: !vrc.buffer) {
  %words = arith.constant 6 : i32
  %rank = arith.constant 2 : i32
  %shape = arith.constant 131075 : i32
  %unused = arith.constant 0 : i32
  %perm = arith.constant 1 : i32
  %desc = vrc.dispatch_desc_create %words, %rank, %shape, %unused, %unused, %perm {
    kernel_id = 238 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32"]
  } : (i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %desc(%input, %output) {
    argument_kinds = ["buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 16, 1>,
    kernel_id = 238 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// CHECK: buffer_word_limits = [{buffer_arg = 0 : i64, factors = [2]}, {buffer_arg = 1 : i64, factors = [2]}]
// CHECK-SAME: kernel = "udononnx_transpose_f32"

// -----

func.func @unknown_shape(%input: !vrc.buffer, %output: !vrc.buffer, %shape: i32) {
  %words = arith.constant 6 : i32
  %rank = arith.constant 2 : i32
  %unused = arith.constant 0 : i32
  %perm = arith.constant 1 : i32
  %desc = vrc.dispatch_desc_create %words, %rank, %shape, %unused, %unused, %perm {
    kernel_id = 238 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32"]
  } : (i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %desc(%input, %output) {
    argument_kinds = ["buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 16, 1>,
    kernel_id = 238 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// CHECK: buffer_word_limits = [{buffer_arg = 1 : i64, factors = [2]}]
// CHECK-SAME: kernel = "udononnx_transpose_f32"

// -----

func.func @invalid_transpose(%input: !vrc.buffer, %output: !vrc.buffer) {
  %words = arith.constant 6 : i32
  %rank = arith.constant 2 : i32
  %shape = arith.constant 131075 : i32
  %zero = arith.constant 0 : i32
  %desc = vrc.dispatch_desc_create %words, %rank, %shape, %zero, %zero, %zero {
    kernel_id = 238 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32"]
  } : (i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  // expected-error @+1 {{static Device transpose axis map is not a permutation}}
  %event = vrc.dispatch %desc(%input, %output) {
    argument_kinds = ["buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 16, 1>,
    kernel_id = 238 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}
