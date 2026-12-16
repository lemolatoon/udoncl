// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-await-to-continuations) --verify-diagnostics %s

module {
  func.func @resume(%execution: i32, %resume_state: i32, %event: !vrc.event, %values: memref<?xi32>) -> i32 attributes {vrc.async_effect = "may_suspend", vrc.execution_id_arg = 0 : i32, vrc.resume_state_arg = 1 : i32} {
    // expected-error@+1 {{value live across vrc.await is not yet persistable; only i32 and f32 frame slots are supported}}
    %status = vrc.await %event : (!vrc.event) -> i32
    %zero = arith.constant 0 : index
    %value = memref.load %values[%zero] : memref<?xi32>
    %sum = arith.addi %status, %value : i32
    return %sum : i32
  }
}
