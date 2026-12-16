// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each --verify-diagnostics %s

module {
  func.func @residual_spill(%value: i32) attributes {
    vrc.export_id = 91 : i32
  } {
    // expected-error@+1 {{async persistent storage must be materialized to SSA before scalar Udon lowering}}
    udonhl.spill_store %value[0] {storage_key = "SystemInt32"} : i32
    %loaded = udonhl.spill_load [0] {storage_key = "SystemInt32"} : i32
    return
  }
}
