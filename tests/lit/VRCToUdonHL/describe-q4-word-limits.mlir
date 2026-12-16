// RUN: %vrc-opt --split-input-file --vrc-describe-unity-device-kernels %s | %FileCheck %s

// The affine Q4 kernel reads the active matrix, packed block words and zero
// points, and writes one output plane per active split.
// CHECK: buffer_word_limits = [
// CHECK-SAME: {buffer_arg = 0 : i64, factors = [6, 8]}
// CHECK-SAME: {buffer_arg = 1 : i64, constant_divisor = 32 : i64, constant_multiplier = 4 : i64, factors = [8], scale_factors = [7]}
// CHECK-SAME: {buffer_arg = 2 : i64, constant_divisor = 32 : i64, factors = [8], scale_factors = [7]}
// CHECK-SAME: {buffer_arg = 3 : i64, constant_divisor = 64 : i64, factors = [8], final_constant_divisor = 4 : i64, scale_factors = [7]}
// CHECK-SAME: {buffer_arg = 4 : i64, factors = [6, 7, 11]}
// CHECK-SAME: {buffer_arg = 5 : i64, factors = [6, 7, 10]}
// CHECK-SAME: kernel = "udononnx_matmul_nbits_q4_zero_points"

func.func @matmul_nbits(%input: !vrc.buffer, %weights: !vrc.buffer,
                       %scales: !vrc.buffer, %zeros: !vrc.buffer,
                       %previous: !vrc.buffer, %output: !vrc.buffer,
                       %m: i32, %n: i32, %k: i32, %blocks: i32,
                       %splits: i32, %partial_planes: i32) {
  %desc = vrc.dispatch_desc_create %m, %n, %k, %blocks, %splits, %partial_planes {
    kernel_id = 250 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32"]
  } : (i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %desc(%input, %weights, %scales, %zeros, %previous, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "buffer", "buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 16, 1>,
    kernel_id = 250 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "read", "read", "read", "read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// -----

// CHECK: buffer_word_limits = [
// CHECK-SAME: {buffer_arg = 0 : i64, factors = [5, 7]}
// CHECK-SAME: {buffer_arg = 1 : i64, constant_divisor = 32 : i64, constant_multiplier = 4 : i64, factors = [7], scale_factors = [6]}
// CHECK-SAME: {buffer_arg = 2 : i64, constant_divisor = 32 : i64, factors = [7], scale_factors = [6]}
// CHECK-SAME: {buffer_arg = 3 : i64, factors = [5, 6, 10]}
// CHECK-SAME: {buffer_arg = 4 : i64, factors = [5, 6, 9]}
// CHECK-SAME: kernel = "udononnx_matmul_nbits_q4"

func.func @matmul_nbits_symmetric(%input: !vrc.buffer, %weights: !vrc.buffer,
                                  %scales: !vrc.buffer, %previous: !vrc.buffer,
                                  %output: !vrc.buffer, %m: i32, %n: i32,
                                  %k: i32, %blocks: i32, %splits: i32,
                                  %partial_planes: i32) {
  %desc = vrc.dispatch_desc_create %m, %n, %k, %blocks, %splits, %partial_planes {
    kernel_id = 235 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32"]
  } : (i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %desc(%input, %weights, %scales, %previous, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 16, 1>,
    kernel_id = 235 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "read", "read", "read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}
