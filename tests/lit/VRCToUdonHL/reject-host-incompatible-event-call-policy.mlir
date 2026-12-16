// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-substitute-runtime-intrinsics) --verify-diagnostics %s

module attributes {vrc.host_stage = "udonhl"} {
  func.func private @event_status(!vrc.event) -> i32 attributes {vrc.intrinsic = "event_status"}
  func.func private @await(!vrc.event) -> i32 attributes {vrc.intrinsic = "await", vrc.async_effect = "may_suspend"}
  func.func @runtime(%event: !vrc.event) -> i32 attributes {vrc.async_effect = "may_suspend"} {
    %current = udonhl.call @event_status(%event) {call_policy = #udonhl<call_policy normal>} : (!vrc.event) -> i32
    // expected-error@+1 {{'udonhl.call' op may_suspend callee requires may_suspend call policy}}
    %completed = udonhl.call @await(%event) {call_policy = #udonhl<call_policy normal>} : (!vrc.event) -> i32
    return %completed : i32
  }
}
