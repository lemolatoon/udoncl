// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK: initial = "0.00000{{[0-9]*}}", name = "__vrc_constant_{{[0-9]+}}", type = "SystemSingle"

module attributes {
  vrc.async_stage = "udon-static-v1",
  vrc.host_stage = "udonhl"
} {
  func.func @small_float() -> f32 attributes {
    vrc.export_id = 1 : i32
  } {
    %value = arith.constant 9.99999974E-6 : f32
    return %value : f32
  }
}
