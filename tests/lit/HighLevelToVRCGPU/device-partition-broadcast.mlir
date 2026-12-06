// RUN: %vrc-opt --pass-pipeline='builtin.module(builtin.module(vrc-plan-assigned-unity-buffer-layout),vrc-plan-device-partitions{device-cost=4700},vrc-materialize-device-partitions,builtin.module(vrc-describe-canonical-unity-buffers))' --verify-diagnostics %s | %FileCheck %s
// RUN: %vrc-opt --pass-pipeline='builtin.module(builtin.module(vrc-plan-assigned-unity-buffer-layout),vrc-plan-device-partitions{device-cost=4700},vrc-materialize-device-partitions,builtin.module(vrc-lower-gather-device))' --verify-diagnostics %s | %FileCheck %s --check-prefix=LOWERED
// RUN: %vrc-opt --pass-pipeline='builtin.module(builtin.module(vrc-plan-assigned-unity-buffer-layout),vrc-plan-device-partitions{device-cost=4400},vrc-materialize-device-partitions)' %s 2>&1 | %FileCheck %s --check-prefix=TOO-SMALL

// Two compact 128-word targets cost 2432 each. The full output remains the
// original 256-word texture. Its assembly draw costs at most 4608 units.
// CHECK: byte_size = 512 : i64, id = 5 : i64, name = "private_5", texture_height = 2 : i32, texture_width = 64 : i32
// CHECK-SAME: byte_size = 512 : i64, id = 6 : i64, name = "private_6", texture_height = 2 : i32, texture_width = 64 : i32
// CHECK: vrc.dispatch {{.*}}global_size = array<i32: 64, 2, 1>
// CHECK: vrc.await
// CHECK: vrc.dispatch {{.*}}global_size = array<i32: 64, 2, 1>
// CHECK: vrc.await
// CHECK: vrc.dispatch {{.*}}global_size = array<i32: 64, 4, 1>
// CHECK: vrc.await
// CHECK-LABEL: func.func @aliasing
// CHECK: vrc.dispatch {{.*}}kernel_id = 4096 : i32
// CHECK: vrc.await
// CHECK: gpu.func @broadcast_tile_0
// CHECK-SAME: memref<128xf32>
// CHECK-SAME: known_grid_size = array<i32: 64, 2, 1>
// CHECK: gpu.func @broadcast_tile_1
// CHECK-SAME: memref<128xf32>
// CHECK-SAME: known_grid_size = array<i32: 64, 2, 1>
// CHECK: gpu.func @broadcast_merge
// CHECK-SAME: memref<128xf32>, {{.*}}memref<128xf32>, {{.*}}memref<256xf32>
// LOWERED: entry_name = "broadcast_tile_1", global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 64, 2, 1>
// LOWERED: %[[ROW_BASE:.*]] = arith.constant 2 : index
// LOWERED: arith.addi {{.*}}, %[[ROW_BASE]] : index
// LOWERED: vrcgpu.word_load @arg0{{.*}}element_count = 256 : i32, row_pitch = 64 : i32
// LOWERED: vrcgpu.word_load @arg1{{.*}}element_count = 64 : i32, row_pitch = 64 : i32
// LOWERED: vrcgpu.word_load @arg2{{.*}}element_count = 4 : i32, row_pitch = 4 : i32
// LOWERED: vrc.texture_shape = array<i32: 64, 2>, vrc.words = 128 : i32
// LOWERED: entry_name = "broadcast_merge", global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 64, 4, 1>
// LOWERED: vrcgpu.word_load @arg0{{.*}}element_count = 128 : i32, row_pitch = 64 : i32
// LOWERED: vrcgpu.word_load @arg1{{.*}}element_count = 128 : i32, row_pitch = 64 : i32
// LOWERED: vrc.texture_shape = array<i32: 64, 4>, vrc.words = 256 : i32

// At 4400 the complete merge no longer fits. All sites retain the original
// render target and the planner diagnoses the shared kernel once.
// TOO-SMALL-COUNT-1: warning: cannot partition oversized Device dispatch for kernel 4096 (broadcast): estimated 4864 units, budget 4400
// TOO-SMALL-NOT: warning:
// TOO-SMALL: func.func @run
// TOO-SMALL: vrc.dispatch {{.*}}kernel_id = 4096 : i32
// TOO-SMALL: func.func @aliasing
// TOO-SMALL: vrc.dispatch {{.*}}kernel_id = 4096 : i32
// TOO-SMALL-NOT: gpu.func @broadcast_tile
module {
  module @host {
    func.func @run() -> i32 attributes {vrc.async_effect = "may_suspend"} {
      %full = "vrc.assigned_buffer"() {resource_id = 1 : i32, texture_id = 1 : i32, capacity_bytes = 1024 : i64, format = "rgba8_unorm"} : () -> !vrc.buffer
      %row = "vrc.assigned_buffer"() {resource_id = 2 : i32, texture_id = 2 : i32, capacity_bytes = 256 : i64, format = "rgba8_unorm"} : () -> !vrc.buffer
      %channel = "vrc.assigned_buffer"() {resource_id = 3 : i32, texture_id = 3 : i32, capacity_bytes = 16 : i64, format = "rgba8_unorm"} : () -> !vrc.buffer
      %output = "vrc.assigned_buffer"() {resource_id = 4 : i32, texture_id = 4 : i32, capacity_bytes = 1024 : i64, format = "rgba8_unorm"} : () -> !vrc.buffer
      %desc = vrc.dispatch_desc_create {kernel_id = 4096 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
      %event = vrc.dispatch %desc(%full, %row, %channel, %output) {kernel_id = 4096 : i32, global_size = array<i32: 64, 4, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "buffer", "buffer", "buffer"], resource_accesses = ["read", "read", "read", "write"]} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
      %token = builtin.unrealized_conversion_cast %event : !vrc.event to i32
      %awaited = builtin.unrealized_conversion_cast %token : i32 to !vrc.event
      %status = vrc.await %awaited : (!vrc.event) -> i32
      return %status : i32
    }
    func.func @aliasing(%a: !vrc.buffer, %b: !vrc.buffer, %c: !vrc.buffer, %out: !vrc.buffer) -> i32 attributes {vrc.async_effect = "may_suspend"} {
      %desc = vrc.dispatch_desc_create {kernel_id = 4096 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
      // expected-warning@+1 {{cannot partition oversized Device dispatch for kernel 4096 (broadcast): estimated 4864 units, budget 4700}}
      %event = vrc.dispatch %desc(%a, %b, %c, %out) {kernel_id = 4096 : i32, global_size = array<i32: 64, 4, 1>, global_offset = array<i32: 0, 0, 0>, local_size = array<i32: 1, 1, 1>, argument_kinds = ["buffer", "buffer", "buffer", "buffer"], resource_accesses = ["read", "read", "read", "write"]} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
      %status = vrc.await %event : (!vrc.event) -> i32
      return %status : i32
    }
  }
  module @device attributes {vrc.texel_format = "rgba32_float"} {
    gpu.module @device_gpu_4096 {
      gpu.func @broadcast(%full: memref<256xf32>, %row: memref<64xf32>, %channel: memref<4xf32>, %out: memref<256xf32>) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 64, 4, 1>, vrc.fragment_cost = {loads = 3 : i64}, vrc.gather_proven, vrc.kernel_id = 4096 : i32, vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 256 : i32} {
        %x = gpu.global_id x
        %y = gpu.global_id y
        %width = arith.constant 64 : index
        %rowStart = arith.muli %y, %width : index
        %index = arith.addi %x, %rowStart : index
        %last = arith.constant 63 : index
        %mirror = arith.subi %last, %x : index
        %flipped = arith.addi %rowStart, %mirror : index
        %a = memref.load %full[%flipped] : memref<256xf32>
        %b = memref.load %row[%x] : memref<64xf32>
        %c = memref.load %channel[%y] : memref<4xf32>
        %product = arith.mulf %a, %b : f32
        %sum = arith.addf %product, %c : f32
        memref.store %sum, %out[%index] : memref<256xf32>
        gpu.return
      }
    }
  }
}
