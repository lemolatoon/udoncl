// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: name = "__udoncl_buffer_pool"

module attributes {
  vrc.host_stage = "udonhl",
  vrc.unity_buffer_pool = [
    {id = 1 : i32, logical_bytes = 0 : i32, heap_slot = "__udoncl_buffer_1"}
  ]
} {
  func.func @empty_buffer_view() attributes {vrc.export_id = 63 : i32} {
    return
  }
}
