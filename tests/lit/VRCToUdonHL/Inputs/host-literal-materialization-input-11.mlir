module attributes {
  vrc.async_stage = "udon-static-v1",
  vrc.host_direct_color_allocations = [{allocation = "direct_color_candidate", color = 8 : i32, physical_type = "SystemInt32", storage_domain = "writable", value_id = "function:materialize:region:0:block:0:operation:4:result:0"}],
  vrc.host_literal_allocation_version = 1 : i32,
  vrc.host_literal_allocations = [{color = 0 : i32, key_id = "SystemInt32:0x1", physical_type = "SystemInt32", placement = "resident_shared"}, {color = 1 : i32, key_id = "SystemInt32:0x4", physical_type = "SystemInt32", placement = "resident_shared"}, {color = 2 : i32, key_id = "SystemInt32:0x6", physical_type = "SystemInt32", placement = "resident_shared"}],
  vrc.host_stage = "udonhl",
  vrc.host_writable_allocation_version = 2 : i32
} {
  func.func @materialize() -> i32 attributes {vrc.export_id = 91 : i32} {
    %seed1 = arith.constant 1 : i32
    %seed4 = arith.constant 4 : i32
    %seed6 = arith.constant 6 : i32
    %value = "udonhl.literal_materialize"() <{
      color = 7 : i32,
      generated_version = 1 : i32,
      helper_scratch = 0 : i32,
      instance_id = "test:i32:16",
      literal = 22 : i32,
      literal_key = "SystemInt32:0x16",
      physical_type = "SystemInt32",
      recipe = "rematerialize_i32",
      required_externs = ["SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32", "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"],
      seed_bindings = [{color = 0 : i32, literal_key = "SystemInt32:0x1", physical_type = "SystemInt32", storage_domain = "resident"}, {color = 1 : i32, literal_key = "SystemInt32:0x4", physical_type = "SystemInt32", storage_domain = "resident"}, {color = 2 : i32, literal_key = "SystemInt32:0x6", physical_type = "SystemInt32", storage_domain = "resident"}],
      storage_domain = "writable"
    }> : () -> i32
    %result = arith.addi %value, %value : i32
    return %result : i32
  }
}
