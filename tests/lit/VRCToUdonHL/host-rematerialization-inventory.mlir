// RUN: %vrc-opt --vrc-discover-host-rematerialization %s > %t.0
// RUN: %FileCheck %s --check-prefix=INVENTORY '--implicit-check-not=value_role = "static_resource_index"' '--implicit-check-not=site_id = "backend:' '--implicit-check-not=consumer_id = "backend:' < %t.0
// RUN: %FileCheck %s --check-prefix=INVENTORYX1 < %t.0
// RUN: %FileCheck %s --check-prefix=INVENTORYX2 < %t.0
// RUN: %FileCheck %s --check-prefix=INVENTORYX3 < %t.0
// RUN: %vrc-opt --vrc-discover-host-rematerialization %s > %t.1
// RUN: diff %t.0 %t.1
// RUN: %vrc-opt --vrc-discover-host-rematerialization --vrc-allocate-host-storage %s > %t.2
// RUN: %FileCheck %s --check-prefix=ALLOCATION < %t.2
// RUN: %vrc-opt --vrc-discover-host-rematerialization --vrc-allocate-host-storage --vrc-allocate-host-storage %s > %t.3
// RUN: %vrc-opt --vrc-discover-host-rematerialization --vrc-discover-host-rematerialization %s > %t.4
// RUN: %vrc-opt %s > %t.5
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 6 < %s > %t.input6
// RUN: not %vrc-opt --vrc-discover-host-rematerialization %t.input6 > %t.6.stdout 2> %t.6.stderr
// RUN: %FileCheck %s --check-prefix=ERROR6 < %t.6.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 7 < %t.0 > %t.input7
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input7 > %t.7.stdout 2> %t.7.stderr
// RUN: %FileCheck %s --check-prefix=ERROR7 < %t.7.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 8 < %t.0 > %t.input8
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input8 > %t.8.stdout 2> %t.8.stderr
// RUN: %FileCheck %s --check-prefix=ERROR8 < %t.8.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 9 < %t.0 > %t.input9
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input9 > %t.9.stdout 2> %t.9.stderr
// RUN: %FileCheck %s --check-prefix=ERROR9 < %t.9.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 10 < %t.0 > %t.input10
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input10 > %t.10.stdout 2> %t.10.stderr
// RUN: %FileCheck %s --check-prefix=ERROR10 < %t.10.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 11 < %t.0 > %t.input11
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input11 > %t.11.stdout 2> %t.11.stderr
// RUN: %FileCheck %s --check-prefix=ERROR11 < %t.11.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 12 < %t.0 > %t.input12
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input12 > %t.12.stdout 2> %t.12.stderr
// RUN: %FileCheck %s --check-prefix=ERROR12 < %t.12.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 13 < %t.0 > %t.input13
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input13 > %t.13.stdout 2> %t.13.stderr
// RUN: %FileCheck %s --check-prefix=ERROR13 < %t.13.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 14 < %t.0 > %t.input14
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input14 > %t.14.stdout 2> %t.14.stderr
// RUN: %FileCheck %s --check-prefix=ERROR14 < %t.14.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 15 < %t.0 > %t.input15
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input15 > %t.15.stdout 2> %t.15.stderr
// RUN: %FileCheck %s --check-prefix=ERROR15 < %t.15.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 16 < %t.0 > %t.input16
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input16 > %t.16.stdout 2> %t.16.stderr
// RUN: %FileCheck %s --check-prefix=ERROR16 < %t.16.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 17 < %t.0 > %t.input17
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input17 > %t.17.stdout 2> %t.17.stderr
// RUN: %FileCheck %s --check-prefix=ERROR17 < %t.17.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 18 < %t.0 > %t.input18
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input18 > %t.18.stdout 2> %t.18.stderr
// RUN: %FileCheck %s --check-prefix=ERROR18 < %t.18.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 19 < %t.0 > %t.input19
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input19 > %t.19.stdout 2> %t.19.stderr
// RUN: %FileCheck %s --check-prefix=ERROR19 < %t.19.stderr
// RUN: not %vrc-opt --vrc-allocate-host-storage %S/Inputs/host-rematerialization-inventory-input-20.mlir > %t.20.stdout 2> %t.20.stderr
// RUN: %FileCheck %s --check-prefix=ERROR20 < %t.20.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-rematerialization-inventory-variants.json 21 < %t.0 > %t.input21
// RUN: not %vrc-opt --vrc-allocate-host-storage %t.input21 > %t.21.stdout 2> %t.21.stderr
// RUN: %FileCheck %s --check-prefix=ERROR21 < %t.21.stderr
// RUN: not %vrc-opt --vrc-allocate-host-storage %S/Inputs/host-rematerialization-inventory-input-22.mlir > %t.22.stdout 2> %t.22.stderr
// RUN: %FileCheck %s --check-prefix=ERROR22 < %t.22.stderr

// INVENTORY-DAG: vrc.host_literal_inventory_version = 1 : i32
// INVENTORY-DAG: vrc.host_literal_keys
// INVENTORY-DAG: vrc.host_literal_uses
// INVENTORY-DAG: origin = "backend"
// INVENTORY-DAG: origin = "source"
// INVENTORY-DAG: kind = "unity_buffer_id"
// INVENTORY-DAG: kind = "unity_buffer_pool_index"
// INVENTORY-DAG: kind = "unity_buffer_token"
// INVENTORY-DAG: kind = "arith_constant"
// INVENTORY-DAG: value = "0x80000000"
// INVENTORY-DAG: value = "0x1"
// INVENTORY-DAG: value = "0x100000001"
// INVENTORY-DAG: literal_key = "SystemInt32:0x2A", logical_type = "i32"
// INVENTORY-DAG: literal_key = "SystemInt32:0x2A", logical_type = "index"
// INVENTORY-DAG: literal_key = "SystemInt32:0xFFFFFFFF", logical_type = "i8"
// INVENTORY-DAG: literal_key = "SystemInt32:0xFFFFFFFF", logical_type = "i16"
// INVENTORY-DAG: literal_key = "unsupported:i2:0x1", logical_type = "i2"
// INVENTORY-DAG: context_free_recipes = [], key_id = "unsupported:i2:0x1"
// INVENTORY-DAG: physical_type = "unsupported", supported = false
// INVENTORY-DAG: "rematerialize_i32"
// INVENTORY-DAG: "rematerialize_f32_bits"
// INVENTORY-DAG: "rematerialize_i1"
// INVENTORY-DAG: "rematerialize_i64"
// INVENTORY-DAG: vrc.host_literal_use_site_version = 3 : i32
// INVENTORY-DAG: value_role = "source_operand"
// INVENTORY-DAG: vrc.host_literal_use_sites
// INVENTORY-DAG: vrc.host_literal_scratch_instances
// INVENTORY-DAG: vrc.host_literal_consumer_groups
// INVENTORY-DAG: site_id = "function:scratch_groups:region:0:block:0:operation:2:operand:0"
// INVENTORY-DAG: site_id = "function:scratch_groups:region:0:block:0:operation:2:operand:1"
// INVENTORY-DAG: site_id = "function:scratch_groups:region:0:block:0:operation:3:operand:0"
// INVENTORY-DAG: site_id = "function:scratch_groups:region:0:block:0:operation:3:operand:1"
// INVENTORY-DAG: site_id = "function:scratch_groups:region:0:block:0:operation:5:operand:1"
// INVENTORY-DAG: group_id = "function:scratch_groups:region:0:block:0:operation:2:scratch:SystemInt32"
// INVENTORY-DAG: site_ids = ["function:scratch_groups:region:0:block:0:operation:3:operand:0", "function:scratch_groups:region:0:block:0:operation:3:operand:1"]
// INVENTORYX1-COUNT-1: value = "0xFFFFFFFF"
// INVENTORYX1-NOT: value = "0xFFFFFFFF"
// INVENTORYX2-COUNT-1: value = "0x2A"
// INVENTORYX2-NOT: value = "0x2A"
// INVENTORYX3-COUNT-3: function:scratch_groups:region:0:block:0:operation:3:literal:SystemInt32:0xB:logical:i32
// INVENTORY-DAG: value = "0xFFFFFFFF"
// INVENTORY-DAG: scratch_eligible = false
// ALLOCATION-DAG: vrc.host_writable_allocation_version = 2 : i32
// ALLOCATION-DAG: storage_domain = "writable"
// ALLOCATION-DAG: placement = "resident_shared"
// ALLOCATION-DAG: selected_alternative = "direct"
// ALLOCATION-DAG: storage_domain = "writable"
// ERROR6: error: invalid Unity buffer pool literal inventory
// ERROR7: error: invalid Host literal inventory schema
// ERROR8: error: invalid Host literal key inventory
// ERROR9: error: invalid Host literal key inventory
// ERROR10: error: invalid Host literal key inventory
// ERROR11: error: invalid Host literal key inventory
// ERROR12: error: invalid Host literal use inventory
// ERROR13: error: invalid Host literal use-site schema
// ERROR14: error: invalid Host literal use-site entry
// ERROR15: error: invalid Host literal scratch instance
// ERROR16: error: noncanonical Host scratch instance identity
// ERROR17: error: invalid Host literal consumer group member
// ERROR18: error: invalid Host literal use-site entry
// ERROR19: error: invalid Host literal use-site entry
// ERROR20: error: invalid Host literal use-site entry
// ERROR21: error: invalid Host literal consumer group member
// ERROR22: error: Host literal allocation lacks its inventory

module attributes {
  vrc.unity_buffer_pool = [
    {id = 7 : i32},
    {id = 3 : i32}
  ]
} {
  func.func @branch_literal() -> i32 {
    %c13 = arith.constant 13 : i32
    cf.br ^next(%c13 : i32)
  ^next(%value: i32):
    return %value : i32
  }

  func.func private @external_passthrough(i32) -> i32

  func.func @external_caller() -> i32 {
    %c7 = arith.constant 7 : i32
    %result = func.call @external_passthrough(%c7) : (i32) -> i32
    return %result : i32
  }

  func.func private @internal_callee(%value: i32) -> i32 {
    return %value : i32
  }

  func.func private @mixed_logical_consumer(i8, i32)

  func.func @mixed_logical_literals() {
    %narrow = arith.constant -1 : i8
    %integer = arith.constant -1 : i32
    func.call @mixed_logical_consumer(%narrow, %integer) : (i8, i32) -> ()
    return
  }

  func.func @internal_caller() -> i32 {
    %c9 = arith.constant 9 : i32
    %result = func.call @internal_callee(%c9) : (i32) -> i32
    return %result : i32
  }

  func.func @nested_direct(%value: i32, %condition: i1) -> i32 {
    %result = scf.if %condition -> (i32) {
      %c5 = arith.constant 5 : i32
      %sum = arith.addi %value, %c5 : i32
      scf.yield %sum : i32
    } else {
      scf.yield %value : i32
    }
    return %result : i32
  }

  func.func @zeta() -> (i1, i64) {
    %true = arith.constant true
    %wide = arith.constant 4294967297 : i64
    return %true, %wide : i1, i64
  }

  func.func @scratch_groups() -> i32 {
    %c11 = arith.constant 11 : i32
    %c22 = arith.constant 22 : i32
    %first = arith.addi %c11, %c22 : i32
    %duplicate = arith.addi %c11, %c11 : i32
    %c33 = arith.constant 33 : i32
    %second = arith.addi %first, %c33 : i32
    %result = arith.addi %second, %duplicate : i32
    return %result : i32
  }

  func.func @scratch_reuse() -> i32 {
    %c11 = arith.constant 11 : i32
    %c22 = arith.constant 22 : i32
    %first = arith.addi %c11, %c22 : i32
    %c33 = arith.constant 33 : i32
    %c44 = arith.constant 44 : i32
    %second = arith.addi %c33, %c44 : i32
    return %second : i32
  }

  func.func @alpha(%condition: i1) -> (i32, f32, index, i2) {
    %integer = arith.constant -1 : i32
    %floating = arith.constant -0.000000e+00 : f32
    %shared = arith.constant 42 : i32
    %narrow = arith.constant -1 : i8
    %half = arith.constant -1 : i16
    %unsupported = arith.constant 1 : i2
    %nested = scf.if %condition -> (index) {
      %index = arith.constant 42 : index
      scf.yield %index : index
    } else {
      %zero = arith.constant 0 : index
      scf.yield %zero : index
    }
    return %integer, %floating, %nested, %unsupported : i32, f32, index, i2
  }
}
