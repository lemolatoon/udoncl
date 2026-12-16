// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=name = "__udoncl_buffer_1", type = "UnityEngineRenderTexture"' '--implicit-check-not=name = "__udoncl_buffer_2", type = "UnityEngineRenderTexture"' '--implicit-check-not=udonasm.push "__udoncl_buffer_1"' '--implicit-check-not=udonasm.push "__udoncl_buffer_2"' < %t

// CHECK-DAG: name = "__udoncl_buffer_pool"
// CHECK-DAG: type = "UnityEngineRenderTextureArray"
// CHECK-DAG: name = "__udoncl_buffer_copy_material"
// CHECK-DAG: udonasm.push "__udoncl_buffer_pool"
// CHECK-DAG: SystemObjectArray.__Get__SystemInt32__SystemObject
// CHECK-DAG: udonasm.push "__udoncl_buffer_copy_material"
// CHECK-DAG: name = "__udoncl_completed_event"
// CHECK-DAG: VRCSDKBaseVRCGraphics.__Blit__UnityEngineTexture_UnityEngineRenderTexture_UnityEngineMaterial__SystemVoid

module attributes {
  vrc.host_stage = "udonhl",
  vrc.unity_buffer_pool = [
    {id = 1 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_buffer_1"},
    {id = 2 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_buffer_2"}
  ]
} {
  func.func @copy_full() attributes {vrc.export_id = 6 : i32} {
    %bytes = arith.constant 4 : i32
    %zero = arith.constant 0 : i32
    %source_id = arith.constant 1 : i32
    %destination_id = arith.constant 2 : i32
    %source, %source_status = vrc.buffer_alloc %source_id, %bytes {
      format = "rgba8_unorm", usage = "storage",
      vrc.unity_buffer_id = 1 : i32,
      vrc.unity_heap_slot = "__udoncl_buffer_1",
      vrc.unity_logical_bytes = 4 : i32
    } : (i32, i32) -> (!vrc.buffer, i32)
    %destination, %destination_status = vrc.buffer_alloc %destination_id, %bytes {
      format = "rgba8_unorm", usage = "storage",
      vrc.unity_buffer_id = 2 : i32,
      vrc.unity_heap_slot = "__udoncl_buffer_2",
      vrc.unity_logical_bytes = 4 : i32
    } : (i32, i32) -> (!vrc.buffer, i32)
    %event = vrc.buffer_copy %source, %destination, %zero, %zero, %bytes {
      vrc.unity_copy_material_slot = "__udoncl_buffer_copy_material"
    } : (!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event
    return
  }
}
