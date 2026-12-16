// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK-DAG: name = "__udoncl_static_tensors"
// CHECK-DAG: type = "UnityEngineTexture2DArray"
// CHECK-DAG: UnityEngineTexture2DArray.__Get__SystemInt32__UnityEngineTexture2D
// CHECK-DAG: SystemInt32.__op_LessThan__SystemInt32_SystemInt32__SystemBoolean
// CHECK-DAG: SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: UnityEngineMaterial.__SetTexture__SystemString_UnityEngineTexture__SystemVoid
// CHECK-DAG: VRCSDKBaseVRCGraphics.__Blit__UnityEngineTexture_UnityEngineRenderTexture_UnityEngineMaterial__SystemVoid

module attributes {
  vrc.host_stage = "udonhl",
  vrc.unity_buffer_pool = [
    {id = 1 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_buffer_1"}
  ]
} {
  func.func @static_dispatch() attributes {vrc.export_id = 62 : i32} {
    %id = arith.constant 1 : i32
    %bytes = arith.constant 4 : i32
    %zero = arith.constant 0 : i32
    %output, %status = vrc.buffer_alloc %id, %bytes {
      format = "rgba8_unorm", usage = "storage"
    } : (i32, i32) -> (!vrc.buffer, i32)
    %weight = "vrc.static_buffer"() {
      byte_size = 4 : i32, resource_id = 0 : i32
    } : () -> !vrc.buffer
    %weight_token = builtin.unrealized_conversion_cast %weight : !vrc.buffer to i32
    %recovered_token = arith.addi %weight_token, %zero : i32
    %recovered_weight = builtin.unrealized_conversion_cast %recovered_token : i32 to !vrc.buffer
    %desc = vrc.dispatch_desc_create {
      kernel_id = 1 : i32, scalar_kinds = []
    } : () -> !vrc.dispatch_desc
    %event = vrc.dispatch %desc(%recovered_weight, %output) {
      argument_kinds = ["buffer", "buffer"],
      resource_accesses = ["read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 1, 1, 1>,
      kernel_id = 1 : i32,
      local_size = array<i32: 1, 1, 1>,
      vrc.unity_dispatch_material_slot = "__udoncl_kernel_material_1",
      vrc.unity_output_resource_index = 1 : i32,
      vrc.unity_resource_heap_slots = ["", "__udoncl_buffer_1"]
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }
}
