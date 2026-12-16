// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl) --verify-each %s > %t.3
// RUN: %FileCheck %s --check-prefix=STAGE3X < %t.3
// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl,vrc-lower-udonhl-to-udonasm) --verify-each %s > %t.4
// RUN: %FileCheck %s --check-prefix=STAGE4X < %t.4

// STAGE3X-DAG: cf.cond_br
// STAGE4X-DAG: udonasm.jump_if_false
// STAGE4X-DAG: SystemInt32.__op_LessThan__SystemInt32_SystemInt32__SystemBoolean

module {
  func.func @sum_to(%n: i32) -> i32 attributes {vrc.export_id = 3 : i32} {
    %zero = arith.constant 0 : i32
    cf.br ^loop(%zero, %zero : i32, i32)
  ^loop(%index: i32, %sum: i32):
    %condition = arith.cmpi slt, %index, %n : i32
    cf.cond_br %condition, ^body, ^exit(%sum : i32)
  ^body:
    %next_sum = arith.addi %sum, %index : i32
    %one = arith.constant 1 : i32
    %next_index = arith.addi %index, %one : i32
    cf.br ^loop(%next_index, %next_sum : i32, i32)
  ^exit(%result: i32):
    return %result : i32
  }
}
