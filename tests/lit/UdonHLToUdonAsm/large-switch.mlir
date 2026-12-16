// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t
// RUN: %FileCheck %s --check-prefix=CHECK2 < %t

// CHECK1-COUNT-15: SystemInt32.__op_LessThan__SystemInt32_SystemInt32__SystemBoolean
// CHECK1-NOT: SystemInt32.__op_LessThan__SystemInt32_SystemInt32__SystemBoolean
// CHECK2-COUNT-16: SystemInt32.__op_Equality__SystemInt32_SystemInt32__SystemBoolean
// CHECK2-NOT: SystemInt32.__op_Equality__SystemInt32_SystemInt32__SystemBoolean

module attributes {vrc.host_stage = "udonhl"} {
  func.func @resume_dispatch(%state: i32) attributes {
    vrc.export_id = 6 : i32
  } {
    cf.switch %state : i32, [
      default: ^default,
      0: ^case0,
      1: ^case1,
      2: ^case2,
      3: ^case3,
      4: ^case4,
      5: ^case5,
      6: ^case6,
      7: ^case7,
      8: ^case8,
      9: ^case9,
      10: ^case10,
      11: ^case11,
      12: ^case12,
      13: ^case13,
      14: ^case14,
      15: ^case15
    ]
  ^case0:
    return
  ^case1:
    return
  ^case2:
    return
  ^case3:
    return
  ^case4:
    return
  ^case5:
    return
  ^case6:
    return
  ^case7:
    return
  ^case8:
    return
  ^case9:
    return
  ^case10:
    return
  ^case11:
    return
  ^case12:
    return
  ^case13:
    return
  ^case14:
    return
  ^case15:
    return
  ^default:
    return
  }
}
