module attributes {
  vrc.async_stage = "udon-static-v1",
  vrc.host_direct_color_allocations = [],
  vrc.host_literal_allocation_version = 1 : i32,
  vrc.host_literal_allocations = [{color = 0 : i32, key_id = "SystemInt32:0xF", physical_type = "SystemInt32", placement = "resident_shared"}],
  vrc.host_stage = "udonhl",
  vrc.host_writable_allocation_version = 2 : i32
} {
  func.func @materialize() -> i32 attributes {vrc.export_id = 91 : i32} {
    %seed15 = arith.constant 15 : i32
    %value = "udonhl.literal_materialize"() <{
      color = 7 : i32,
      generated_version = 1 : i32,
      helper_scratch = 0 : i32,
      instance_id = "test:i32:F",
      literal = 15 : i32,
      literal_key = "SystemInt32:0xF",
      physical_type = "SystemInt32",
      recipe = "rematerialize_i32",
      required_externs = [],
      seed_bindings = [{color = 0 : i32, literal_key = "SystemInt32:0xF", physical_type = "SystemInt32", storage_domain = "resident"}],
      storage_domain = "writable"
    }> : () -> i32
    return %value : i32
  }
}
