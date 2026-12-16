// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl,vrc-lower-udonhl-to-udonasm) --verify-each %s > %t.7
// RUN: %FileCheck %s --check-prefix=STAGE7X < %t.7

// STAGE7X-DAG: type = "SystemInt64"

module {
  func.func private @accept_flags(%flags: i64) -> i32 {
    %one = arith.constant 1 : i32
    return %one : i32
  }
  func.func @use_flags() -> i32 attributes {vrc.export_id = 6 : i32} {
    %flags = arith.constant 5 : i64
    %result = func.call @accept_flags(%flags) : (i64) -> i32
    return %result : i32
  }
}
