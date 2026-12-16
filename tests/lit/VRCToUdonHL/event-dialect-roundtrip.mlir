// RUN: %vrc-opt --verify-each %s > %t
// RUN: %vrc-opt --verify-each %t > %t.reparsed
// RUN: diff %t %t.reparsed

module {
  func.func @poll(%event: !vrc.event) -> i32 attributes {vrc.async_effect = "may_suspend"} {
    %current = vrc.event_status %event : (!vrc.event) -> i32
    %completed = vrc.await %event : (!vrc.event) -> i32
    return %completed : i32
  }
}
