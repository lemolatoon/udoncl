// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=udonhl.async_bind_event' < %t

// CHECK-DAG: name = "__udoncl_async_pending_object"

module attributes {vrc.host_stage = "udon-static-v1"} {
  func.func @start(%frame: i32, %pc: i32) attributes {
    vrc.export_id = 8 : i32,
    vrc.parameter_names = ["frame", "pc"],
    vrc.public_name = "Start"
  } {
    %event = builtin.unrealized_conversion_cast %frame : i32 to !vrc.event
    "udonhl.async_bind_event"(%event) <{object_id = 1 : i32}> : (!vrc.event) -> ()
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
