// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-substitute-runtime-intrinsics) --verify-each %s > %t.12
// RUN: %FileCheck %s --check-prefix=STAGE12X '--implicit-check-not=@event_status' '--implicit-check-not=@await' < %t.12

// STAGE12X-DAG: vrc.event_status
// STAGE12X-DAG: vrc.await

module attributes {vrc.host_stage = "udonhl"} {
  func.func private @event_status(!vrc.event) -> i32 attributes {vrc.intrinsic = "event_status"}
  func.func private @await(!vrc.event) -> i32 attributes {vrc.intrinsic = "await", vrc.async_effect = "may_suspend"}
  func.func @runtime(%event: !vrc.event) -> i32 attributes {vrc.async_effect = "may_suspend"} {
    %current = udonhl.call @event_status(%event) {call_policy = #udonhl<call_policy normal>} : (!vrc.event) -> i32
    %completed = udonhl.call @await(%event) {call_policy = #udonhl<call_policy may_suspend>} : (!vrc.event) -> i32
    return %completed : i32
  }
}
