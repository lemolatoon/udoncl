// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-describe-unity-device-kernels %s | %FileCheck %s

func.func @activation(%x: !vrc.buffer, %previous: !vrc.buffer,
                      %output: !vrc.buffer, %count: i32, %mode: i32,
                      %nan: i32, %coefficient: f32, %alpha: f32, %beta: f32) {
  %desc = vrc.dispatch_desc_create %count, %mode, %nan, %coefficient, %alpha, %beta {
    kernel_id = 233 : i32, scalar_kinds = ["i32", "i32", "i32", "f32", "f32", "f32"]
  } : (i32, i32, i32, f32, f32, f32) -> !vrc.dispatch_desc
  %event = vrc.dispatch %desc(%x, %previous, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "f32", "f32", "f32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 4, 1>,
    kernel_id = 233 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}

// CHECK: buffer_word_limits = [{buffer_arg = 0 : i64, factors = [3]}, {buffer_arg = 1 : i64, factors = [3]}, {buffer_arg = 2 : i64, factors = [3]}]
// CHECK-SAME: kernel = "udondnn_large_activation_forward"

// -----

func.func @too_many(%x: !vrc.buffer, %previous: !vrc.buffer, %output: !vrc.buffer,
                    %mode: i32, %nan: i32, %coefficient: f32, %alpha: f32, %beta: f32) {
  %count = arith.constant 32769 : i32
  %desc = vrc.dispatch_desc_create %count, %mode, %nan, %coefficient, %alpha, %beta {
    kernel_id = 233 : i32, scalar_kinds = ["i32", "i32", "i32", "f32", "f32", "f32"]
  } : (i32, i32, i32, f32, f32, f32) -> !vrc.dispatch_desc
  // expected-error @below {{guarded Device word count is outside its launch extent}}
  %event = vrc.dispatch %desc(%x, %previous, %output) {
    argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "f32", "f32", "f32"],
    global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 8192, 4, 1>,
    kernel_id = 233 : i32, local_size = array<i32: 1, 1, 1>,
    resource_accesses = ["read", "read", "write"]
  } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
  return
}
