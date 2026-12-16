// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each --verify-diagnostics %s

// expected-error@+1 {{final Udon data table requires 17 slots, exceeding capacity 4; fixed=4, scalar_registers=3, async_persistent=0, typed_arrays=1, constants=1, other=8; constant_types={SystemInt32:1}; other_types={SystemInt32:8}. Reduce public exports/resources, scalar register pressure, cached constants, or raw-address scratch state}}
module attributes {
  vrc.async_stage = "udon-static-v1",
  vrc.host_stage = "udonhl",
  vrc.scalar_register_budget = 1 : i32, vrc.data_slot_capacity = 4 : i32
} {
  func.func @spill(%left: i32, %right: i32) -> i32 attributes {
    vrc.export_id = 1 : i32
  } {
    %zero = arith.constant 0 : i32
    %left_copy = arith.addi %left, %zero : i32
    %right_copy = arith.addi %right, %zero : i32
    %result = arith.addi %left_copy, %right_copy : i32
    return %result : i32
  }
}
