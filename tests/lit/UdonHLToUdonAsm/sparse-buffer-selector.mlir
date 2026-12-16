// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=name = "__udoncl_sparse_buffer_7"' '--implicit-check-not=name = "__udoncl_sparse_buffer_42"' < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t
// RUN: %FileCheck %s --check-prefix=CHECK2 < %t

// CHECK-DAG: kind = "unity_buffer_token"
// CHECK1-COUNT-3: SystemInt32.__op_Equality__SystemInt32_SystemInt32__SystemBoolean
// CHECK1-NOT: SystemInt32.__op_Equality__SystemInt32_SystemInt32__SystemBoolean
// CHECK2-COUNT-2: SystemObjectArray.__Get__SystemInt32__SystemObject
// CHECK2-NOT: SystemObjectArray.__Get__SystemInt32__SystemObject

module attributes {
  vrc.host_stage = "udonhl",
  vrc.unity_buffer_pool = [
    {id = 7 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_sparse_buffer_7"},
    {id = 42 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_sparse_buffer_42"}
  ]
} {
  func.func @selector_pressure(%output_id: i32) attributes {
    vrc.export_id = 64 : i32
  } {
    %bytes = arith.constant 4 : i32
    %output, %status = vrc.buffer_alloc %output_id, %bytes {
      format = "rgba8_unorm", usage = "storage"
    } : (i32, i32) -> (!vrc.buffer, i32)
    %desc = vrc.dispatch_desc_create {
      kernel_id = 1 : i32, scalar_kinds = []
    } : () -> !vrc.dispatch_desc
    %event = vrc.dispatch %desc(%output) {
      argument_kinds = ["buffer"],
      resource_accesses = ["write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 1, 1, 1>,
      kernel_id = 1 : i32,
      local_size = array<i32: 1, 1, 1>,
      vrc.unity_dispatch_material_slot = "__udoncl_kernel_material_1",
      vrc.unity_output_resource_index = 0 : i32,
      vrc.unity_resource_heap_slots = [""]
    } : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    return
  }
}
