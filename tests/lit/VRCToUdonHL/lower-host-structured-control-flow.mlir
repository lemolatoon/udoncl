// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl) --verify-each %s > %t.5
// RUN: %FileCheck %s --check-prefix=STAGE5X '--implicit-check-not=scf.' '--implicit-check-not=ub.poison' < %t.5
// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl,vrc-lower-udonhl-to-udonasm) --verify-each %s > %t.6
// RUN: %FileCheck %s --check-prefix=STAGE6X < %t.6

// STAGE5X-DAG: cf.cond_br
// STAGE6X-DAG: udonasm.jump_if_false

module {
  func.func @choose(%condition_value: i32, %value: i32) -> i32 attributes {vrc.export_id = 5 : i32} {
    %zero = arith.constant 0 : i32
    %condition = arith.cmpi ne, %condition_value, %zero : i32
    %poison = ub.poison : i32
    %result = scf.if %condition -> (i32) {
      scf.yield %value : i32
    } else {
      scf.yield %poison : i32
    }
    return %result : i32
  }
}
