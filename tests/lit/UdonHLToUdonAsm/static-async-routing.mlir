// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=udonhl.async_' < %t

// CHECK-DAG: name = "__vrc_f8_async_route_0_0_frame"
// CHECK-DAG: name = "__vrc_f8_async_route_0_0_pc"
// CHECK-DAG: name = "__vrc_return_address_i32"
// CHECK-DAG: name = "__udoncl_async_completion_object"
// CHECK-DAG: name = "__udoncl_async_completion_status"
// CHECK-DAG: name = "__udoncl_async_pending_object"
// CHECK-DAG: name = "__udoncl_async_command_kind"
// CHECK-DAG: name = "__udoncl_async_command_buffer"
// CHECK-DAG: name = "__udoncl_async_command_offset"
// CHECK-DAG: name = "__udoncl_async_command_size"
// CHECK-DAG: name = "__udoncl_async_command_pointer"
// CHECK-DAG: name = "__udoncl_async_complete"
// CHECK-DAG: SystemInt32.__op_Equality__SystemInt32_SystemInt32__SystemBoolean
// CHECK-DAG: SystemConvert.__ToUInt32__SystemInt32__SystemUInt32
// CHECK-DAG: udonasm.jump_indirect "__vrc_internal_bank_0_return"

module attributes {vrc.host_stage = "udon-static-v1"} {
  func.func @start(%frame: i32, %pc: i32) attributes {
    vrc.export_id = 8 : i32,
    vrc.parameter_names = ["frame", "pc"],
    vrc.public_name = "Start"
  } {
    "udonhl.async_resume"(%frame, %pc) : (i32, i32) -> ()
    return
  }
  func.func private @continuation() attributes {
    vrc.async_frame_id = 1 : i32
  } {
    cf.br ^resume
  ^resume:
    "udonhl.async_resume_point"() <{
      frame_id = 1 : i32,
      resume_pc = 2 : i32
    }> : () -> ()
    return
  }
  func.func @__udoncl_async_complete(%object: i32, %status: i32) attributes {
    vrc.compiler_async_completion,
    vrc.udon_event = "__udoncl_async_complete"
  } {
    "udonhl.async_resume"(%object, %status) : (i32, i32) -> ()
    return
  }
}
