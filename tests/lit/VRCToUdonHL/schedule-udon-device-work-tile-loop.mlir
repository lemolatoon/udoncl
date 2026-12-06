// RUN: %vrc-opt --vrc-schedule-udon-device-work="pre-launch-device-budget device-cost-budget=10 host-cost-budget=4096 fragment-weight=1" --vrc-lower-host-to-async --async-func-to-async-runtime --vrc-prepare-udon-async-runtime --vrc-discover-host-rematerialization --vrc-allocate-host-storage --vrc-lower-udon-async-runtime %s | %FileCheck %s --implicit-check-not='udonhl.spill_load {{.*}} : !vrc.dispatch_desc'

// Both draws cost 6. The budget of 10 requires a checkpoint before the
// second draw with the first already queued. The backedge must retain the
// tile cursor and carry occupancy without restarting an earlier draw.
// CHECK-LABEL: func.func @tile_loop(
// CHECK: ^[[HEADER:bb[0-9]+]](%[[TILE:[0-9]+]]: i32, %[[OCCUPIED:[0-9]+]]: i32):
// CHECK-DAG: udonhl.spill_store %[[OCCUPIED]]{{\[}}[[CARRY_SLOT:[0-9]+]]] {{.*}} : i32
// CHECK-DAG: udonhl.spill_store %[[TILE]]{{\[}}[[TILE_SLOT:[0-9]+]]] {{.*}} : i32
// CHECK: udonhl.spill_load{{\[}}[[TILE_SLOT]]] {{.*}} : i32
// CHECK: arith.cmpi ult
// CHECK: %[[ORDINAL:[0-9]+]] = udonhl.spill_load{{\[}}[[TILE_SLOT]]] {{.*}} : i32
// CHECK: %[[POS:[0-9]+]] = arith.muli %[[ORDINAL]],
// CHECK: udonhl.spill_store %[[POS]]{{\[}}[[POSITION_SLOT:[0-9]+]]] {{.*}} : i32
// CHECK: arith.constant 4 : i32
// CHECK-NEXT: arith.cmpi sgt
// CHECK: "udonhl.async_resume_point"{{.*}}resume_pc = 1 : i32
// CHECK: %[[OFFSET1:[0-9]+]] = udonhl.spill_load{{\[}}[[POSITION_SLOT]]] {{.*}} : i32
// CHECK: %[[WINDOW:[0-9]+]] = vrc.dispatch_desc_create %[[OFFSET1]] {kernel_id = 21 : i32
// CHECK: vrc.dispatch %[[WINDOW]](
// CHECK: arith.constant 6 : i32
// CHECK: arith.addi
// CHECK: arith.constant 4 : i32
// CHECK-NEXT: arith.cmpi sgt
// CHECK: "udonhl.async_resume_point"{{.*}}resume_pc = 2 : i32
// CHECK: %[[FLAGS:[0-9]+]] = udonhl.spill_load{{\[}}[[CARRY_SLOT]]] {{.*}} : i32
// CHECK: %[[OFFSET2:[0-9]+]] = udonhl.spill_load{{\[}}[[POSITION_SLOT]]] {{.*}} : i32
// CHECK: %[[MERGE:[0-9]+]] = vrc.dispatch_desc_create %[[OFFSET2]], %[[FLAGS]] {kernel_id = 22 : i32
// CHECK: vrc.dispatch %[[MERGE]](
// CHECK: %[[CURRENT:[0-9]+]] = udonhl.spill_load{{\[}}[[TILE_SLOT]]] {{.*}} : i32
// CHECK: %[[NEXT:[0-9]+]] = arith.addi %[[CURRENT]],
// CHECK: %[[OLD_FLAGS:[0-9]+]] = udonhl.spill_load{{\[}}[[CARRY_SLOT]]] {{.*}} : i32
// CHECK: %[[NEXT_FLAGS:[0-9]+]] = arith.xori %[[OLD_FLAGS]],
// CHECK: cf.br ^[[HEADER]](%[[NEXT]], %[[NEXT_FLAGS]] : i32, i32)
func.func @tile_loop(%input: !vrc.buffer, %window: !vrc.buffer, %carry: !vrc.buffer, %tileCount: i32) -> i32
    attributes {vrc.async_effect = "may_suspend", vrc.export_id = 1 : i32,
                vrc.parameter_names = ["input", "window", "carry", "tiles"], vrc.public_name = "TileLoop"} {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %stride = arith.constant 32 : i32
  cf.br ^header(%zero, %zero : i32, i32)
^header(%tile: i32, %occupied: i32):
  %continue = arith.cmpi ult, %tile, %tileCount : i32
  cf.cond_br %continue, ^body, ^finished
^body:
  %offset = arith.muli %tile, %stride : i32
  %load = vrc.dispatch_desc_create %offset {kernel_id = 21 : i32, scalar_kinds = ["i32"]} : (i32) -> !vrc.dispatch_desc
  %loaded = vrc.dispatch %load(%input, %window) {argument_kinds = ["buffer", "buffer", "i32"], resource_accesses = ["read", "write"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 3, 1, 1>, kernel_id = 21 : i32, local_size = array<i32: 1, 1, 1>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  %merge = vrc.dispatch_desc_create %offset, %occupied {kernel_id = 22 : i32, scalar_kinds = ["i32", "i32"]} : (i32, i32) -> !vrc.dispatch_desc
  %merged = vrc.dispatch %merge(%window, %carry) {argument_kinds = ["buffer", "buffer", "i32", "i32"], resource_accesses = ["read", "write"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 3, 1, 1>, kernel_id = 22 : i32, local_size = array<i32: 1, 1, 1>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
  %forthcoming = arith.addi %tile, %one : i32
  %remaining = arith.xori %occupied, %one : i32
  cf.br ^header(%forthcoming, %remaining : i32, i32)
^finished:
  return %occupied : i32
}
