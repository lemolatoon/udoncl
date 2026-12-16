module attributes {
  vrc.host_direct_color_allocations = [{color = 99 : i32}],
  vrc.host_writable_allocation_version = 2 : i32,
  vrc.host_stage = "udonhl"
} {
  func.func @candidate_only() -> i32 attributes {vrc.export_id = 92 : i32} {
    %value = arith.constant 22 : i32
    return %value : i32
  }
}
