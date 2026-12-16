// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-describe-unity-device-kernels %s | %FileCheck %s

// OpTensor bounds its broadcast inputs by packed dimensions and its previous
// and output words by the active count.
// CHECK: buffer_word_limits = [
// CHECK-SAME: {buffer_arg = 0 : i64, factors = [], packed_u16_factors = [5, 6]}
// CHECK-SAME: {buffer_arg = 1 : i64, factors = [], packed_u16_factors = [7, 8]}
// CHECK-SAME: {buffer_arg = 2 : i64, factors = [4]}
// CHECK-SAME: {buffer_arg = 3 : i64, factors = [4]}
// CHECK-SAME: kernel = "udondnn_large_op_tensor"

func.func @broadcast(%a: !vrc.buffer, %b: !vrc.buffer, %previous: !vrc.buffer,
                     %output: !vrc.buffer, %count: i32, %a_nc: i32, %a_hw: i32,
                     %b_nc: i32, %b_hw: i32, %c_nc: i32, %c_hw: i32,
                     %options: i32, %alpha_a: f32, %alpha_b: f32, %beta: f32) {
  %desc = vrc.dispatch_desc_create %count, %a_nc, %a_hw, %b_nc, %b_hw, %c_nc, %c_hw, %options, %alpha_a, %alpha_b, %beta {
    kernel_id = 234 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32", "f32"]
  } : (i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, f32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %desc(%a, %b, %previous, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32", "f32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 16, 1>,
    kernel_id = 234 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "read", "read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// -----

func.func @zero_dimension(%a: !vrc.buffer, %b: !vrc.buffer, %previous: !vrc.buffer,
                          %output: !vrc.buffer, %count: i32, %alpha: f32, %beta: f32) {
  %zero_half = arith.constant 65536 : i32
  %one_pair = arith.constant 65537 : i32
  %options = arith.constant 1 : i32
  %desc = vrc.dispatch_desc_create %count, %one_pair, %zero_half, %one_pair, %one_pair, %one_pair, %one_pair, %options, %alpha, %alpha, %beta {
    kernel_id = 234 : i32, scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32", "f32"]
  } : (i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, f32) -> !vrc.dispatch_desc
  // expected-error @below {{Device buffer word limit has a zero packed dimension}}
  %event = vrc.dispatch %desc(%a, %b, %previous, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32", "f32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 16, 1>,
    kernel_id = 234 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "read", "read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}
