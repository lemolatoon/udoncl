// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t

// CHECK: initial = "0", name = "[[ZERO:__vrc_constant_[0-9]+]]", type = "SystemInt32"
// CHECK: udonasm.push "[[ZERO]]"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.copy

module attributes {
  vrc.host_stage = "udonhl",
  vrc.unity_buffer_pool = [
    {id = 1 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_buffer_1"}
  ]
} {
  func.func @release_status() -> i32 attributes {vrc.export_id = 61 : i32} {
    %id = arith.constant 1 : i32
    %bytes = arith.constant 4 : i32
    %buffer, %allocation_status = vrc.buffer_alloc %id, %bytes {
      format = "rgba8_unorm", usage = "storage"
    } : (i32, i32) -> (!vrc.buffer, i32)
    %release_status = vrc.buffer_release %buffer : (!vrc.buffer) -> i32
    return %release_status : i32
  }
}
