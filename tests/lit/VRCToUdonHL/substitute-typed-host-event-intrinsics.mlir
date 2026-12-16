// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl,vrc-substitute-runtime-intrinsics) --verify-each %s > %t.13
// RUN: %FileCheck %s --check-prefix=STAGE13X '--implicit-check-not=func.call ' '--implicit-check-not=udonhl.call ' < %t.13

// STAGE13X-DAG: vrc.event_status
// STAGE13X-DAG: vrc.await

module {
  func.func private @event_status(!vrc.event) -> i32 attributes {vrc.intrinsic = "event_status"}
  func.func private @await(!vrc.event) -> i32 attributes {vrc.intrinsic = "await", vrc.async_effect = "may_suspend"}
  func.func @runtime(%event: !vrc.event) -> i32 attributes {vrc.async_effect = "may_suspend"} {
    %current = func.call @event_status(%event) : (!vrc.event) -> i32
    %completed = func.call @await(%event) : (!vrc.event) -> i32
    return %completed : i32
  }
}
