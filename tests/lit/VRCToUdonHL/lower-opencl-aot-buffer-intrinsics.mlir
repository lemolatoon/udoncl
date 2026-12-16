// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-opencl-aot-intrinsics) --verify-each %s > %t.2
// RUN: %FileCheck %s --check-prefix=STAGE2X '--implicit-check-not=@__vrc_opencl_' < %t.2
// RUN: %FileCheck %s --check-prefix=STAGE2X1 < %t.2
// RUN: %FileCheck %s --check-prefix=STAGE2X2 < %t.2
// RUN: %FileCheck %s --check-prefix=STAGE2X3 < %t.2
// RUN: %FileCheck %s --check-prefix=STAGE2X4 < %t.2
// RUN: %FileCheck %s --check-prefix=STAGE2X5 < %t.2

// STAGE2X-DAG: vrc.static_buffer
// STAGE2X-DAG: vrc.buffer_alloc
// STAGE2X-DAG: vrc.buffer_release
// STAGE2X-DAG: vrc.buffer_upload
// STAGE2X-DAG: vrc.buffer_readback
// STAGE2X-DAG: vrc.dispatch_desc_create
// STAGE2X-DAG: vrc.dispatch
// STAGE2X-DAG: vrc.await
// STAGE2X-DAG: vrc.async_effect = "may_suspend"
// STAGE2X-DAG: scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32"]
// STAGE2X-DAG: kernel_id = 221 : i32
// STAGE2X-DAG: kernel_id = 233 : i32
// STAGE2X-DAG: kernel_id = 234 : i32
// STAGE2X-DAG: kernel_id = 247 : i32
// STAGE2X-DAG: kernel_id = 248 : i32
// STAGE2X-DAG: kernel_id = 254 : i32
// STAGE2X-DAG: scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32"]
// STAGE2X-DAG: resource_accesses = ["read", "read", "write"]
// STAGE2X-DAG: resource_accesses = ["read", "read", "read", "write"]
// STAGE2X1-COUNT-1: global_size = array<i32: 8192, 4, 1>
// STAGE2X1-NOT: global_size = array<i32: 8192, 4, 1>
// STAGE2X2-COUNT-1: global_size = array<i32: 8192, 16, 1>
// STAGE2X2-NOT: global_size = array<i32: 8192, 16, 1>
// STAGE2X3-COUNT-1: global_size = array<i32: 512, 1, 1>
// STAGE2X3-NOT: global_size = array<i32: 512, 1, 1>
// STAGE2X4-COUNT-1: global_size = array<i32: 16384, 1, 1>
// STAGE2X4-NOT: global_size = array<i32: 16384, 1, 1>
// STAGE2X5-COUNT-1: global_size = array<i32: 1, 1, 1>

module {
  func.func private @__vrc_opencl_static_tensor(i32, i32) -> i32
  func.func private @__vrc_opencl_buffer_alloc(i32, i32) -> i32
  func.func private @__vrc_opencl_buffer_release(i32) -> i32
  func.func private @__vrc_opencl_buffer_upload(i32, i32, i32, i32) -> i32
  func.func private @__vrc_opencl_buffer_readback(i32, i32, i32, i32) -> i32
  func.func private @__vrc_opencl_await(i32) -> i32
  func.func private @__vrc_opencl_dispatch_udonblas_sgemm(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32) -> i32
  func.func private @__vrc_opencl_dispatch_udonblas_arena_sgemm(i32, i32, i32, i32, i32, i32, i32, i32, f32) -> i32
  func.func private @__vrc_opencl_dispatch_udondnn_large_activation(i32, i32, i32, i32, i32, i32, f32, f32, f32) -> i32
  func.func private @__vrc_opencl_dispatch_udondnn_large_op_tensor(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, f32) -> i32
  func.func private @__vrc_opencl_dispatch_udonaten_argmax_reduce(i32, i32, i32, i32) -> i32
  func.func private @__vrc_opencl_dispatch_udonaten_argmax_finalize(i32, i32, i32, i32, i32, i32) -> i32
  func.func private @__vrc_opencl_dispatch_udonaten_normal(i32, i32, i32, i32, i32, i32, i32, i32, f32, f32) -> i32
  func.func private @blocking_transfer(%token: i32, %offset: i32, %bytes: i32, %pointer: i32) -> i32 {
    %event = func.call @__vrc_opencl_buffer_readback(%token, %offset, %bytes, %pointer) : (i32, i32, i32, i32) -> i32
    %status = func.call @__vrc_opencl_await(%event) : (i32) -> i32
    return %status : i32
  }
  func.func @run(%bytes: i32, %zero: i32, %pointer: i32, %one: i32, %scalar: f32) -> i32 {
    %static_id = arith.constant 0 : i32
    %static_bytes = arith.constant 4 : i32
    %static = func.call @__vrc_opencl_static_tensor(%static_id, %static_bytes) : (i32, i32) -> i32
    %input = func.call @__vrc_opencl_buffer_alloc(%one, %bytes) : (i32, i32) -> i32
    %output = func.call @__vrc_opencl_buffer_alloc(%one, %bytes) : (i32, i32) -> i32
    %upload = func.call @__vrc_opencl_buffer_upload(%input, %zero, %bytes, %pointer) : (i32, i32, i32, i32) -> i32
    %dispatch = func.call @__vrc_opencl_dispatch_udonblas_sgemm(%input, %output, %one, %one, %one, %zero, %zero, %one, %one, %one, %scalar, %scalar) : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32) -> i32
    %arena = func.call @__vrc_opencl_dispatch_udonblas_arena_sgemm(%static, %input, %output, %one, %one, %one, %zero, %zero, %scalar) : (i32, i32, i32, i32, i32, i32, i32, i32, f32) -> i32
    %activation = func.call @__vrc_opencl_dispatch_udondnn_large_activation(%input, %input, %output, %bytes, %zero, %one, %scalar, %scalar, %scalar) : (i32, i32, i32, i32, i32, i32, f32, f32, f32) -> i32
    %pointwise = func.call @__vrc_opencl_dispatch_udondnn_large_op_tensor(%input, %static, %input, %output, %bytes, %one, %one, %one, %one, %one, %one, %zero, %scalar, %scalar, %scalar) : (i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, f32) -> i32
    %argmax_reduce = func.call @__vrc_opencl_dispatch_udonaten_argmax_reduce(%input, %output, %zero, %bytes) : (i32, i32, i32, i32) -> i32
    %argmax_finalize = func.call @__vrc_opencl_dispatch_udonaten_argmax_finalize(%input, %output, %static, %zero, %bytes, %one) : (i32, i32, i32, i32, i32, i32) -> i32
    %normal = func.call @__vrc_opencl_dispatch_udonaten_normal(%input, %output, %bytes, %bytes, %one, %zero, %zero, %zero, %scalar, %scalar) : (i32, i32, i32, i32, i32, i32, i32, i32, f32, f32) -> i32
    %status = func.call @blocking_transfer(%output, %zero, %bytes, %pointer) : (i32, i32, i32, i32) -> i32
    %released = func.call @__vrc_opencl_buffer_release(%output) : (i32) -> i32
    return %status : i32
  }
}
