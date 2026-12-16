module {
  func.func @case() -> i16 {
    %value = "udonhl.literal_materialize"() <{
      color = 0 : i32,
      generated_version = 1 : i32,
      helper_scratch = 0 : i32,
      instance_id = "case:i16:0xFFFFFFFF",
      literal = -1 : i16,
      literal_key = "SystemInt32:0xFFFFFFFF",
      physical_type = "SystemInt32",
      recipe = "rematerialize_i32",
      required_externs = ["SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32", "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"],
      seed_bindings = [{color = 0 : i32, literal_key = "SystemInt32:0x4", physical_type = "SystemInt32", storage_domain = "resident"},
        {color = 1 : i32, literal_key = "SystemInt32:0xF", physical_type = "SystemInt32", storage_domain = "resident"}],
      storage_domain = "writable"
    }> : () -> i16
    return %value : i16
  }
}
