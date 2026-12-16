// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__SystemInt32' '--implicit-check-not=SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32' '--implicit-check-not=SystemInt32.__op_LogicalXor__SystemInt32_SystemInt32__SystemInt32' < %t

// CHECK: {{^}}

module {
  func.func @boolean_bitwise(%lhs: i1, %rhs: i1) -> i1 attributes {vrc.export_id = 1 : i32} {
    %or = arith.ori %lhs, %rhs : i1
    %xor = arith.xori %lhs, %rhs : i1
    %result = arith.andi %or, %xor : i1
    return %result : i1
  }
}
