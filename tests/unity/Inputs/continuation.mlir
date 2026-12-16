module attributes {vrc.host_stage = "udonhl"} {
  func.func @resume(%execution: i32, %resume_state: i32, %event: !vrc.event, %value: i32) -> i32 attributes {
    vrc.async_effect = "may_suspend",
    vrc.execution_id_arg = 0 : i32,
    vrc.export_id = 6 : i32,
    vrc.resume_state_arg = 1 : i32
  } {
    %status = vrc.await %event : (!vrc.event) -> i32
    %sum = arith.addi %status, %value : i32
    return %sum : i32
  }
}
