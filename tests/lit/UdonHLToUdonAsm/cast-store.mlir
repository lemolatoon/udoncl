// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t

// CHECK-DAG: SystemInt32.__op_Equality__SystemInt32_SystemInt32__SystemBoolean
// CHECK1-COUNT-4: udonasm.copy

module attributes {
  vrc.host_stage = "udonhl",
  vrc.unity_buffer_pool = [
    {id = 1 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_buffer_1"}
  ]
} {
  func.func @cast_store(%logical_id: i32, %base: i32) attributes {
    vrc.export_id = 77 : i32
  } {
    %bytes = arith.constant 4 : i32
    %buffer, %status = vrc.buffer_alloc %logical_id, %bytes {
      format = "rgba8_unorm", usage = "storage"
    } : (i32, i32) -> (!vrc.buffer, i32)
    %token = builtin.unrealized_conversion_cast %buffer : !vrc.buffer to i32
    %destination = builtin.unrealized_conversion_cast %base : i32 to !udonhl.ptr<0>
    "udonhl.store"(%token, %destination) <{alignment = 4 : i64}> :
      (i32, !udonhl.ptr<0>) -> ()
    return
  }
}
