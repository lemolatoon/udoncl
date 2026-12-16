// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-describe-unity-device-kernels %s | %FileCheck %s

func.func @equal(%left: !vrc.buffer, %right: !vrc.buffer, %output: !vrc.buffer,
                 %words: i32, %ranks: i32, %l01: i32, %l23: i32, %r01: i32,
                 %r23: i32, %o01: i32, %o23: i32) {
  %descriptor = vrc.dispatch_desc_create %words, %ranks, %l01, %l23, %r01, %r23, %o01, %o23
    {kernel_id = 244 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"]}
    : (i32, i32, i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %descriptor(%left, %right, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"],
    resource_accesses = ["read", "read", "write"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 16384, 1, 1>,
    kernel_id = 244 : i32, local_size = array<i32: 1, 1, 1>
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// CHECK: buffer_word_limits = [{broadcast_input = {output_rank_shift = 6 : i64, output_shape = 9 : i64, ranks = 4 : i64, source_rank_shift = 0 : i64, source_shape = 5 : i64}, buffer_arg = 0 : i64, factors = [3]}, {broadcast_input = {output_rank_shift = 6 : i64, output_shape = 9 : i64, ranks = 4 : i64, source_rank_shift = 3 : i64, source_shape = 7 : i64}, buffer_arg = 1 : i64, factors = [3]}, {buffer_arg = 2 : i64, factors = [3]}]
// CHECK-SAME: kernel = "udononnx_equal_f32"

// -----

func.func @where(%condition: !vrc.buffer, %x: !vrc.buffer, %y: !vrc.buffer,
                 %output: !vrc.buffer, %words: i32, %ranks: i32, %c01: i32,
                 %c23: i32, %x01: i32, %x23: i32, %y01: i32, %y23: i32,
                 %o01: i32, %o23: i32) {
  %descriptor = vrc.dispatch_desc_create %words, %ranks, %c01, %c23, %x01, %x23, %y01, %y23, %o01, %o23
    {kernel_id = 245 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"]}
    : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %descriptor(%condition, %x, %y, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"],
    resource_accesses = ["read", "read", "read", "write"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 16384, 1, 1>,
    kernel_id = 245 : i32, local_size = array<i32: 1, 1, 1>
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// CHECK: buffer_word_limits = [{broadcast_input = {output_rank_shift = 9 : i64, output_shape = 12 : i64, ranks = 5 : i64, source_rank_shift = 0 : i64, source_shape = 6 : i64}, buffer_arg = 0 : i64, factors = [4]}, {broadcast_input = {output_rank_shift = 9 : i64, output_shape = 12 : i64, ranks = 5 : i64, source_rank_shift = 3 : i64, source_shape = 8 : i64}, buffer_arg = 1 : i64, factors = [4]}, {broadcast_input = {output_rank_shift = 9 : i64, output_shape = 12 : i64, ranks = 5 : i64, source_rank_shift = 6 : i64, source_shape = 10 : i64}, buffer_arg = 2 : i64, factors = [4]}, {buffer_arg = 3 : i64, factors = [4]}]
// CHECK-SAME: kernel = "udononnx_where_f32"

// -----

func.func @incompatible(%left: !vrc.buffer, %right: !vrc.buffer, %output: !vrc.buffer) {
  %words = arith.constant 9 : i32
  %ranks = arith.constant 65 : i32
  %left_shape = arith.constant 65538 : i32
  %output_shape = arith.constant 65545 : i32
  %ones = arith.constant 65537 : i32
  %descriptor = vrc.dispatch_desc_create %words, %ranks, %left_shape, %ones, %ones, %ones, %output_shape, %ones
    {kernel_id = 244 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"]}
    : (i32, i32, i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  // expected-error @below {{Device broadcast input does not match the output shape}}
  %event = vrc.dispatch %descriptor(%left, %right, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"],
    resource_accesses = ["read", "read", "write"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 16384, 1, 1>,
    kernel_id = 244 : i32, local_size = array<i32: 1, 1, 1>
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// -----

func.func @expand(%input: !vrc.buffer, %output: !vrc.buffer, %words: i32,
                  %input_rank: i32, %i01: i32, %i23: i32, %i4: i32,
                  %output_rank: i32, %o01: i32, %o23: i32, %o4: i32) {
  %descriptor = vrc.dispatch_desc_create %words, %input_rank, %i01, %i23, %i4, %output_rank, %o01, %o23, %o4
    {kernel_id = 240 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"]}
    : (i32, i32, i32, i32, i32, i32, i32, i32, i32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %descriptor(%input, %output) {
    argument_kinds = ["buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"],
    resource_accesses = ["read", "write"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 16, 1>,
    kernel_id = 240 : i32, local_size = array<i32: 1, 1, 1>
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// CHECK: buffer_word_limits = [{broadcast_input = {output_rank = 7 : i64, output_rank_shift = 0 : i64, output_shape = 8 : i64, ranks = 3 : i64, source_rank_shift = 0 : i64, source_shape = 4 : i64}, buffer_arg = 0 : i64, factors = [2]}, {buffer_arg = 1 : i64, factors = [2]}]
// CHECK-SAME: kernel = "udononnx_expand_f32"
