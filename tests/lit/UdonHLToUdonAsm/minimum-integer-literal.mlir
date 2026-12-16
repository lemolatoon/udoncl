// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=: %SystemInt32, -2147483648' < %t

// CHECK: {{^}}

module attributes {
  vrc.async_stage = "udon-static-v1",
  vrc.host_stage = "udonhl"
} {
  func.func @int_min() -> i32 attributes {
    vrc.export_id = 1 : i32
  } {
    %value = arith.constant -2147483648 : i32
    return %value : i32
  }
}
