// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-await-to-continuations) --verify-each %s > %t.9
// RUN: %FileCheck %s --check-prefix=STAGE9X '--implicit-check-not=vrc.await ' < %t.9
// RUN: %vrc-opt --verify-each %t.9 > %t.10
// RUN: diff %t.9 %t.10

// STAGE9X-DAG: udonhl.frame_create
// STAGE9X-DAG: udonhl.frame_store
// STAGE9X-DAG: udonhl.frame_load
// STAGE9X-DAG: "udonhl.resume_dispatch"
// STAGE9X-DAG: "udonhl.suspend"
// STAGE9X-DAG: vrc.continuation_stage = "udonhl-frame"

module {
  func.func @resume(%execution: i32, %resume_state: i32, %event: !vrc.event, %value: i32) -> i32 attributes {vrc.async_effect = "may_suspend", vrc.execution_id_arg = 0 : i32, vrc.resume_state_arg = 1 : i32} {
    %status = vrc.await %event : (!vrc.event) -> i32
    %sum = arith.addi %status, %value : i32
    return %sum : i32
  }
}
