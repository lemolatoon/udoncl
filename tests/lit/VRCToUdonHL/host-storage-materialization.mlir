// RUN: %vrc-opt --vrc-discover-host-rematerialization --vrc-allocate-host-storage %s > %t.0
// RUN: %FileCheck %s --check-prefix=ALLOCATED < %t.0
// RUN: %vrc-opt --vrc-materialize-host-storage %t.0 > %t.1
// RUN: diff %t.0 %t.1
// RUN: %FileCheck %s --check-prefix=CANDIDATE '--implicit-check-not="udonhl.literal_materialize"' '--implicit-check-not=vrc.host_literal_materialization_version' < %t.1
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 2 < %t.0 > %t.input2
// RUN: %vrc-opt --vrc-materialize-host-storage %t.input2 > %t.2
// RUN: %FileCheck %s --check-prefix=SELECTED < %t.2
// RUN: %FileCheck %s --check-prefix=SELECTEDX1 < %t.2
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 3 < %t.input2 > %t.input3
// RUN: %vrc-opt --vrc-materialize-host-storage %t.input3 > %t.3
// RUN: %FileCheck %s --check-prefix=MIXED '--implicit-check-not=arith.constant 22 : i32' '--implicit-check-not=arith.constant 33 : i32' < %t.3
// RUN: %FileCheck %s --check-prefix=MIXEDX1 < %t.3
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 4 < %t.0 > %t.input4
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input4 > %t.4.stdout 2> %t.4.stderr
// RUN: %FileCheck %s --check-prefix=ERROR4 < %t.4.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 5 < %t.input2 > %t.input5
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input5 > %t.5.stdout 2> %t.5.stderr
// RUN: %FileCheck %s --check-prefix=ERROR5 < %t.5.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 6 < %t.input2 > %t.input6
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input6 > %t.6.stdout 2> %t.6.stderr
// RUN: %FileCheck %s --check-prefix=ERROR6 < %t.6.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 7 < %t.input2 > %t.input7
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input7 > %t.7.stdout 2> %t.7.stderr
// RUN: %FileCheck %s --check-prefix=ERROR7 < %t.7.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 8 < %t.input2 > %t.input8
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input8 > %t.8.stdout 2> %t.8.stderr
// RUN: %FileCheck %s --check-prefix=ERROR8 < %t.8.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 9 < %t.input2 > %t.input9
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input9 > %t.9.stdout 2> %t.9.stderr
// RUN: %FileCheck %s --check-prefix=ERROR9 < %t.9.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 10 < %t.input2 > %t.input10
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input10 > %t.10.stdout 2> %t.10.stderr
// RUN: %FileCheck %s --check-prefix=ERROR10 < %t.10.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 11 < %t.input2 > %t.input11
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input11 > %t.11.stdout 2> %t.11.stderr
// RUN: %FileCheck %s --check-prefix=ERROR11 < %t.11.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 12 < %t.input2 > %t.input12
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input12 > %t.12.stdout 2> %t.12.stderr
// RUN: %FileCheck %s --check-prefix=ERROR12 < %t.12.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 13 < %t.input2 > %t.input13
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input13 > %t.13.stdout 2> %t.13.stderr
// RUN: %FileCheck %s --check-prefix=ERROR13 < %t.13.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 14 < %t.input2 > %t.input14
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input14 > %t.14.stdout 2> %t.14.stderr
// RUN: %FileCheck %s --check-prefix=ERROR14 < %t.14.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 15 < %t.input2 > %t.input15
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input15 > %t.15.stdout 2> %t.15.stderr
// RUN: %FileCheck %s --check-prefix=ERROR15 < %t.15.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 16 < %t.input2 > %t.input16
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input16 > %t.16.stdout 2> %t.16.stderr
// RUN: %FileCheck %s --check-prefix=ERROR16 < %t.16.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 17 < %t.input9 > %t.input17
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input17 > %t.17.stdout 2> %t.17.stderr
// RUN: %FileCheck %s --check-prefix=ERROR17 < %t.17.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-storage-materialization-variants.json 18 < %t.input2 > %t.input18
// RUN: not %vrc-opt --vrc-materialize-host-storage %t.input18 > %t.18.stdout 2> %t.18.stderr
// RUN: %FileCheck %s --check-prefix=ERROR18 < %t.18.stderr
// RUN: %vrc-opt --vrc-materialize-host-storage %t.input3 > %t.19
// RUN: diff %t.3 %t.19

// ALLOCATED: vrc.host_literal_allocations = [
// ALLOCATED-SAME: vrc.host_literal_scratch_allocations = [
// CANDIDATE: {{^}}
// SELECTED-DAG: vrc.host_literal_materialization_version = 1 : i32
// SELECTEDX1-COUNT-1: "udonhl.literal_materialize"
// SELECTEDX1-NOT: "udonhl.literal_materialize"
// SELECTED-DAG: recipe = "rematerialize_i32"
// MIXED-DAG: call @sink_i32(%5, %6)
// MIXEDX1-COUNT-7: "udonhl.literal_materialize"
// MIXEDX1-NOT: "udonhl.literal_materialize"
// MIXED-DAG: logical_type = "i8"
// MIXED-DAG: logical_type = "i32"
// ERROR4: error: invalid Host literal materialization selection schema
// ERROR5: error: invalid Host literal materialization selection schema
// ERROR6: error: Host literal selection has an invalid seed binding
// ERROR7: error: Host literal selection disagrees with allocation
// ERROR8: error: expected attribute value
// ERROR9: error: Host literal selection references an unknown instance
// ERROR10: error: Host literal selection lacks allocation inputs
// ERROR11: error: Host literal selection lacks allocation inputs
// ERROR12: error: invalid Host literal materialization selection
// ERROR13: error: invalid Host literal materialization selection
// ERROR14: error: Host literal selection disagrees with its recipe
// ERROR15: error: Host literal selection disagrees with its recipe
// ERROR16: error: Host literal selection has an invalid seed binding
// ERROR17: error: Host literal selection references an unknown instance
// ERROR18: error: Host literal selection no longer matches its operand

module {
  func.func private @sink_i32(i32, i32)
  func.func private @sink_mixed(i8, i32)

  func.func @materialization_cases() -> i32 {
    %seed1 = arith.constant 1 : i32
    %seed2 = arith.constant 2 : i32
    %seed4 = arith.constant 4 : i32
    %seed6 = arith.constant 6 : i32
    %seed15 = arith.constant 15 : i32
    %c22 = arith.constant 22 : i32
    %c22_duplicate = arith.constant 22 : i32
    %c33 = arith.constant 33 : i32
    %narrow = arith.constant -1 : i8
    %integer = arith.constant -1 : i32
    %duplicate = arith.addi %c22, %c22_duplicate : i32
    %distinct = arith.addi %c22, %c33 : i32
    func.call @sink_i32(%c22, %c33) : (i32, i32) -> ()
    func.call @sink_mixed(%narrow, %integer) : (i8, i32) -> ()
    return %duplicate : i32
  }

  func.func @branch_literal() -> i32 {
    %c7 = arith.constant 7 : i32
    cf.br ^next(%c7 : i32)
  ^next(%value: i32):
    return %value : i32
  }
}
