module {
  func.func @case() -> i32 {
    %value = "udonhl.literal_materialize"() <{
      color = 0 : i32,
      generated_version = 1 : i32,
      helper_scratch = 0 : i32,
      instance_id = "case:i32:0x0",
      literal = 0 : i32,
      literal_key = "SystemInt32:0x0",
      physical_type = "SystemInt32",
      recipe = "rematerialize_i32",
      required_externs = [],
      seed_bindings = [{color = 0 : i32, literal_key = "SystemInt32:0x0", physical_type = "SystemInt32", storage_domain = "resident"}],
      storage_domain = "writable"
    }> : () -> i32
    return %value : i32
  }
}
