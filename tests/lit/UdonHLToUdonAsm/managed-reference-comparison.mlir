// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=SystemInt32.__op_Inequality__' < %t

// CHECK-DAG: SystemObject.__op_Inequality__SystemObject_SystemObject__SystemBoolean

module attributes {
  vrc.host_stage = "udonhl"
} {
  func.func @references_differ(%lhs: !udonhl.ptr<201>,
                               %rhs: !udonhl.ptr<201>) -> i1 attributes {
    vrc.export_id = 63 : i32
  } {
    %different = "udonhl.ref_cmp"(%lhs, %rhs) <{predicate = "ne"}> :
      (!udonhl.ptr<201>, !udonhl.ptr<201>) -> i1
    return %different : i1
  }
}
