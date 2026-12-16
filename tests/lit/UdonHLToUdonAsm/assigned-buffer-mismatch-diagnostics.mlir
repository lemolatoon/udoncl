// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl,vrc-lower-udonhl-to-udonasm) --verify-each --verify-diagnostics %s

module attributes {
  vrc.host_stage = "udonhl",
  vrc.unity_buffer_pool = [
    {id = 7 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_assigned_7"}
  ]
} {
  func.func @assigned_dispatch() attributes {vrc.export_id = 65 : i32} {
    // expected-error@+1 {{assigned buffer does not match the Unity buffer pool}}
    %output = "vrc.assigned_buffer"() {
      capacity_bytes = 8 : i64,
      format = "rgba8_unorm",
      resource_id = 12 : i32,
      texture_id = 7 : i32,
      vrc.unity_heap_slot = "__udoncl_assigned_7"
    } : () -> !vrc.buffer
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
      vrc.unity_resource_heap_slots = ["__udoncl_assigned_7"]
    } : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    return
  }
}
