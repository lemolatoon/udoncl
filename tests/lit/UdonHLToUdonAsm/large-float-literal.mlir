// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=340282346638528859811704183484516925440.0' < %t

// CHECK-DAG: SystemBitConverter.__Int32BitsToSingle__SystemInt32__SystemSingle

module attributes {
  vrc.async_stage = "udon-static-v1",
  vrc.host_stage = "udonhl"
} {
  func.func @large_float() -> f32 attributes {
    vrc.export_id = 1 : i32
  } {
    %value = arith.constant 3.40282347E+38 : f32
    return %value : f32
  }
}
