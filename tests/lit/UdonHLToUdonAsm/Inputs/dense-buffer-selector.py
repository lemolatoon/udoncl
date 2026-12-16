"""Print a synthetic MLIR input for the dense buffer selector regression."""

selector_buffer_count = 260
selector_pool = ',\n    '.join(
    '{id = %d : i32, logical_bytes = 4 : i32, '
    'heap_slot = "__udoncl_selector_buffer_%d"}' % (index, index)
    for index in range(1, selector_buffer_count + 1)
)
selector_pressure_source = r'''module attributes {
  vrc.host_stage = "udonhl",
  vrc.unity_buffer_pool = [
    %s
  ]
} {
  func.func @selector_pressure(%%output_id: i32) attributes {
    vrc.export_id = 64 : i32
  } {
    %%bytes = arith.constant 4 : i32
    %%output, %%status = vrc.buffer_alloc %%output_id, %%bytes {
      format = "rgba8_unorm", usage = "storage"
    } : (i32, i32) -> (!vrc.buffer, i32)
    %%desc = vrc.dispatch_desc_create {
      kernel_id = 1 : i32, scalar_kinds = []
    } : () -> !vrc.dispatch_desc
    %%event = vrc.dispatch %%desc(%%output) {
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
}''' % selector_pool
print(selector_pressure_source)
