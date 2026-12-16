// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl) --verify-diagnostics %s

module {
  // expected-error@+1 {{export id/signature must be unique and use public scalar or one-dimensional array types; opaque resources are internal only}}
  func.func @identity(%value: i1) -> i32 attributes {vrc.export_id = 4 : i32} {
    %zero = arith.constant 0 : i32
    return %zero : i32
  }
}
