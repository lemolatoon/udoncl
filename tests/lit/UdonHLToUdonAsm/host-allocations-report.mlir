// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// The storage report lists every malloc and calloc call of the Host as
// vrc-replace-once-host-allocations recorded it: the static object of a
// once-allocation, or why the call keeps nano-malloc.

// CHECK: udonasm.storage_report = {
// CHECK-SAME: host_allocations = [{bytes = 64 : i64, function = "init", kind = "malloc", object = "init.malloc0", once = "static_constructor", site = "init:malloc0"}, {function = "grow", kind = "calloc", reason = "malloc_dynamic_size", site = "grow:calloc0"}], literal_request_count =
module attributes {vrc.host_allocations = [{bytes = 64 : i64, function = "init", kind = "malloc", object = "init.malloc0", once = "static_constructor", site = "init:malloc0"}, {function = "grow", kind = "calloc", reason = "malloc_dynamic_size", site = "grow:calloc0"}]} {
  func.func @answer() -> i32 attributes {vrc.export_id = 1 : i32} {
    %value = arith.constant 42 : i32
    return %value : i32
  }
}
