module attributes {vrc.host_backend_literal_use_version = 1 : i32, vrc.host_stage = "udonhl", vrc.host_storage_pressure_request = {data_slot_capacity = 1 : i32, measured_data_slots = 3 : i32, required_resident_slot_savings = 2 : i32, schema_version = 1 : i32}, vrc.unity_buffer_pool = [{heap_slot = "__udoncl_output", id = 1 : i32, logical_bytes = 4 : i32}, {heap_slot = "__udoncl_output_2", id = 2 : i32, logical_bytes = 4 : i32}]} {
  func.func @entry() attributes {vrc.export_id = 71 : i32} {
    return
  }
  func.func private @dispatch_static_read() {
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c6_i32 = arith.constant 6 : i32
    %buffer, %status = vrc.buffer_alloc %c1_i32, %c4_i32 {format = "rgba8_unorm", usage = "storage"} : (i32, i32) -> (!vrc.buffer, i32)
    %0 = "vrc.static_buffer"() <{byte_size = 4 : i32, resource_id = 22 : i32}> : () -> !vrc.buffer
    %1 = vrc.dispatch_desc_create  {kernel_id = 1 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %c22_i32 = arith.constant {vrc.host_literal_generated_version = 1 : i32, vrc.host_literal_role = "static_resource_index"} 22 : i32
    %2 = vrc.dispatch %1(%0, %buffer) {argument_kinds = ["buffer", "buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 1 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["read", "write"], vrc.static_kernel_binding_snapshot = {kernel_id = 1 : i32, resources = [{access = "read", kind = "static_tensor", operand_index = 0 : i32, resource_id = 22 : i32}, {access = "write", kind = "allocation", operand_index = 1 : i32, resource_id = 1 : i32}], scalars = [], schema_version = 1 : i32}, vrc.unity_dispatch_material_slot = "__udoncl_kernel_material_1", vrc.unity_output_resource_index = 1 : i32, vrc.unity_resource_heap_slots = ["", "__udoncl_output"], vrc.unity_static_tensor_ids = [22 : i32, -1 : i32]} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }
  func.func private @dispatch_static_read_second() {
    %c2_i32 = arith.constant 2 : i32
    %c4_i32 = arith.constant 4 : i32
    %buffer, %status = vrc.buffer_alloc %c2_i32, %c4_i32 {format = "rgba8_unorm", usage = "storage"} : (i32, i32) -> (!vrc.buffer, i32)
    %0 = "vrc.static_buffer"() <{byte_size = 4 : i32, resource_id = 33 : i32}> : () -> !vrc.buffer
    %1 = vrc.dispatch_desc_create  {kernel_id = 2 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %c33_i32 = arith.constant {vrc.host_literal_generated_version = 1 : i32, vrc.host_literal_role = "static_resource_index"} 33 : i32
    %2 = vrc.dispatch %1(%0, %buffer) static_indices(%c33_i32) {argument_kinds = ["buffer", "buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 2 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["read", "write"], static_resource_positions = array<i32: 0>, vrc.static_kernel_binding_snapshot = {kernel_id = 2 : i32, resources = [{access = "read", kind = "static_tensor", operand_index = 0 : i32, resource_id = 33 : i32}, {access = "write", kind = "allocation", operand_index = 1 : i32, resource_id = 2 : i32}], scalars = [], schema_version = 1 : i32}, vrc.unity_dispatch_material_slot = "__udoncl_kernel_material_2", vrc.unity_output_resource_index = 1 : i32, vrc.unity_resource_heap_slots = ["", "__udoncl_output_2"], vrc.unity_static_tensor_ids = [33 : i32, -1 : i32]} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, i32) -> !vrc.event
    return
  }
}
