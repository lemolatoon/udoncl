// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-materialize-fixed-physical-releases,vrc-materialize-fixed-physical-releases) %s > %t
// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-materialize-fixed-physical-releases,vrc-materialize-fixed-physical-releases) %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s < %t

// CHECK: materialized_count = 0 : i32
// CHECK-SAME: unresolved_count = 1 : i32
// CHECK: vrc.buffer_release

module {
  func.func @finalize(%token: i32) -> i32 {
    %buffer = builtin.unrealized_conversion_cast %token : i32 to !vrc.buffer
    %status = vrc.buffer_release %buffer : (!vrc.buffer) -> i32
    return %status : i32
  }
}
