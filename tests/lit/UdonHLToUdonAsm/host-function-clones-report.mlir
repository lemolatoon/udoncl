// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// The storage report lists the clones of vrc-specialize-host-object-arguments:
// each clone with its function, combination, call sites and operations, the
// call sites that kept the original with their reason, the limits and the
// operations of the function bodies before and after.

// CHECK: udonasm.storage_report = {
// CHECK-SAME: , host_function_clones = {clones = [{call_sites = ["answer:call0"], clone = "measure__left", cloned_from = "measure", combination = [{argument = 0 : i64, objects = ["left"], raw = false}], function = "measure", operations = 11 : i64}], fallbacks = [{call_sites = ["answer:call1"], function = "measure", reason = "no_placement_unlocked"}], growth_budget = 4096 : i64, growth_floor = 4096 : i64, max_clones_per_function = 8 : i64, max_growth_percent = 25 : i64, operations_after = 30 : i64, operations_before = 19 : i64}
module attributes {vrc.host_function_clones = {clones = [{call_sites = ["answer:call0"], clone = "measure__left", cloned_from = "measure", combination = [{argument = 0 : i64, objects = ["left"], raw = false}], function = "measure", operations = 11 : i64}], fallbacks = [{call_sites = ["answer:call1"], function = "measure", reason = "no_placement_unlocked"}], growth_budget = 4096 : i64, growth_floor = 4096 : i64, max_clones_per_function = 8 : i64, max_growth_percent = 25 : i64, operations_after = 30 : i64, operations_before = 19 : i64}} {
  func.func @answer() -> i32 attributes {vrc.export_id = 1 : i32} {
    %value = arith.constant 42 : i32
    return %value : i32
  }
}
