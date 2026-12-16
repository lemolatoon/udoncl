// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=name = "__vrc_f7_buffer_' < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t
// RUN: %vrc-translate --emit-udon-assembly %t -o %t.uasm
// RUN: %FileCheck %s --check-prefix=ASM < %t.uasm

// CHECK-DAG: name = "__udoncl_async_resume_state"
// CHECK-DAG: name = "__udoncl_async_completion_status"
// CHECK-DAG: name = "__udoncl_async_command_kind"
// CHECK-DAG: name = "__udoncl_async_command_buffer"
// CHECK-DAG: name = "__udoncl_async_command_offset"
// CHECK-DAG: name = "__udoncl_async_command_size"
// CHECK-DAG: name = "__udoncl_async_command_pointer"
// CHECK-DAG: name = "__vrc_f7_r_SystemInt32_0"
// CHECK-DAG: initial = "1", name = "__vrc_f7_upload_command"
// CHECK-DAG: initial = "2", name = "__vrc_f7_readback_command"
// CHECK-DAG: udonasm.jump 4294967292
// CHECK1-COUNT-3: udonasm.jump 4294967292
// CHECK1-NOT: udonasm.jump 4294967292

// ASM-DAG: .export transfer
// ASM-DAG: __vrc_f7_await_state_value: %SystemInt32, 0
// ASM-DAG: SystemInt32.__op_Equality__SystemInt32_SystemInt32__SystemBoolean

module attributes {
  vrc.host_stage = "udonhl",
  vrc.unity_buffer_pool = [
    {id = 1 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_buffer_1"}
  ]
} {
  func.func @transfer() -> i32 attributes {
    vrc.async_effect = "may_suspend",
    vrc.export_id = 7 : i32
  } {
    %id = arith.constant 1 : i32
    %bytes = arith.constant 4 : i32
    %zero = arith.constant 0 : i32
    %pointer = arith.constant 16 : i32
    %buffer, %status = vrc.buffer_alloc %id, %bytes {
      format = "rgba8_unorm", usage = "storage"
    } : (i32, i32) -> (!vrc.buffer, i32)
    %loaded_id = arith.addi %id, %zero : i32
    %host_pointer = arith.addi %pointer, %zero : i32
    %recovered = builtin.unrealized_conversion_cast %loaded_id : i32 to !vrc.buffer
    %uploaded = vrc.buffer_upload %recovered, %zero, %bytes, %host_pointer : (!vrc.buffer, i32, i32, i32) -> !vrc.event
    %upload_status = vrc.await %uploaded : (!vrc.event) -> i32
    %read = vrc.buffer_readback %buffer, %zero, %bytes, %pointer : (!vrc.buffer, i32, i32, i32) -> !vrc.event
    %read_status = vrc.await %read : (!vrc.event) -> i32
    %result = arith.addi %upload_status, %read_status : i32
    return %result : i32
  }
}
