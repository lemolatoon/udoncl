// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-literal-storage %s > %t.0
// RUN: %FileCheck %s --check-prefix=SELECTED < %t.0
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-storage %s > %t.1
// RUN: %FileCheck %s --check-prefix=STORAGE < %t.1
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-literal-storage %s > %t.2
// RUN: diff %t.0 %t.2
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 3 < %s > %t.input3
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-literal-storage %t.input3 > %t.3
// RUN: %FileCheck %s --check-prefix=CANDIDATE '--implicit-check-not=vrc.host_literal_selected_placement_version' '--implicit-check-not=vrc.host_literal_selected_placements' '--implicit-check-not=vrc.host_storage_selection' < %t.3
// RUN: %vrc-opt --vrc-allocate-host-literal-storage %S/Inputs/host-backend-literal-dispatch-input-4.mlir > %t.4
// RUN: %FileCheck %s --check-prefix=UNTOUCHED < %t.4
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 5 < %s > %t.input5
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-literal-storage %t.input5 > %t.5.stdout 2> %t.5.stderr
// RUN: %FileCheck %s --check-prefix=ERROR5 < %t.5.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 6 < %s > %t.input6
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-literal-storage %t.input6 > %t.6.stdout 2> %t.6.stderr
// RUN: %FileCheck %s --check-prefix=ERROR6 < %t.6.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 7 < %s > %t.input7
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-literal-storage %t.input7 > %t.7.stdout 2> %t.7.stderr
// RUN: %FileCheck %s --check-prefix=ERROR7 < %t.7.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 8 < %s > %t.input8
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-literal-storage %t.input8 > %t.8.stdout 2> %t.8.stderr
// RUN: %FileCheck %s --check-prefix=ERROR8 < %t.8.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 9 < %s > %t.input9
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-literal-storage %t.input9 > %t.9.stdout 2> %t.9.stderr
// RUN: %FileCheck %s --check-prefix=ERROR9 < %t.9.stderr
// RUN: %vrc-opt --vrc-materialize-host-storage %t.0 > %t.10
// RUN: %FileCheck %s --check-prefix=MATERIALIZEX1 < %t.10
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.10 > %t.11
// RUN: %FileCheck %s --check-prefix=LOWER '--implicit-check-not=initial = "22"' '--implicit-check-not=initial = "33"' < %t.11
// RUN: %vrc-opt --vrc-materialize-host-storage %t.3 > %t.12
// RUN: diff %t.3 %t.12
// RUN: %FileCheck %s --check-prefix=RETAIN '--implicit-check-not="udonhl.literal_materialize"' < %t.12
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.3 > %t.13
// RUN: %FileCheck %s --check-prefix=CANDIDATELOWER < %t.13
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 14 < %t.12 > %t.input14
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input14 > %t.14.stdout 2> %t.14.stderr
// RUN: %FileCheck %s --check-prefix=ERROR14 < %t.14.stderr
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-literal-storage %S/Inputs/host-backend-literal-dispatch-input-15.mlir > %t.15
// RUN: %FileCheck %s --check-prefix=SEEDLESS < %t.15
// RUN: %vrc-opt --vrc-materialize-host-storage %t.15 > %t.16
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.16 > %t.17
// RUN: %FileCheck %s --check-prefix=SYNTHSEED < %t.17
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 18 < %t.10 > %t.input18
// RUN: %vrc-opt --vrc-measure-host-storage-capacity %t.input18 > %t.18
// RUN: %FileCheck %s --check-prefix=MEASURESELECTED '--implicit-check-not=udonasm.data' < %t.18
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 19 < %t.12 > %t.input19
// RUN: %vrc-opt --vrc-measure-host-storage-capacity %t.input19 > %t.19
// RUN: %FileCheck %s --check-prefix=MEASURECANDIDATE < %t.19
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 20 < %t.input18 > %t.input20
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input20 > %t.20
// RUN: %FileCheck %s --check-prefix=NORMAL < %t.20
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input18 > %t.21
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input19 > %t.22.stdout 2> %t.22.stderr
// RUN: %FileCheck %s --check-prefix=ERROR22 < %t.22.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 23 < %t.input3 > %t.input23
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-fit-host-storage-capacity %t.input23 > %t.23
// RUN: %FileCheck %s --check-prefix=FIT < %t.23
// RUN: %FileCheck %s --check-prefix=FITX1 < %t.23
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-fit-host-storage-capacity %t.input23 > %t.24
// RUN: diff %t.23 %t.24
// RUN: %vrc-opt --vrc-verify-host-storage-capacity %t.23 > %t.25
// RUN: %FileCheck %s --check-prefix=VERIFIED < %t.25
// RUN: %vrc-opt --vrc-verify-host-storage-capacity %t.25 > %t.26
// RUN: diff %t.25 %t.26
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.25 > %t.27
// RUN: %FileCheck %s --check-prefix=FINAL < %t.27
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 28 < %t.input23 > %t.input28
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-fit-host-storage-capacity %t.input28 > %t.28
// RUN: %FileCheck %s --check-prefix=ALREADYFIT '--implicit-check-not="udonhl.literal_materialize"' '--implicit-check-not=vrc.host_storage_pressure_request' < %t.28
// RUN: %vrc-opt --vrc-verify-host-storage-capacity %t.28 > %t.29
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 30 < %t.23 > %t.input30
// RUN: not %vrc-opt --vrc-verify-host-storage-capacity %t.input30 > %t.30.stdout 2> %t.30.stderr
// RUN: %FileCheck %s --check-prefix=ERROR30 < %t.30.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 31 < %t.23 > %t.input31
// RUN: not %vrc-opt --vrc-verify-host-storage-capacity %t.input31 > %t.31.stdout 2> %t.31.stderr
// RUN: %FileCheck %s --check-prefix=ERROR31 < %t.31.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 32 < %t.23 > %t.input32
// RUN: not %vrc-opt --vrc-verify-host-storage-capacity %t.input32 > %t.32.stdout 2> %t.32.stderr
// RUN: %FileCheck %s --check-prefix=ERROR32 < %t.32.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 33 < %t.23 > %t.input33
// RUN: not %vrc-opt --vrc-verify-host-storage-capacity %t.input33 > %t.33.stdout 2> %t.33.stderr
// RUN: %FileCheck %s --check-prefix=ERROR33 < %t.33.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 34 < %t.23 > %t.input34
// RUN: not %vrc-opt --vrc-verify-host-storage-capacity %t.input34 > %t.34.stdout 2> %t.34.stderr
// RUN: %FileCheck %s --check-prefix=ERROR34 < %t.34.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 35 < %t.input23 > %t.input35
// RUN: %vrc-opt --verify-each --vrc-materialize-fixed-physical-releases --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-fit-host-storage-capacity --vrc-verify-host-storage-capacity --vrc-lower-udonhl-to-udonasm %t.input35 > %t.35
// RUN: %vrc-opt --verify-each --vrc-finalize-udon-host-storage %t.input35 > %t.36
// RUN: %FileCheck %s --check-prefix=REGISTERED < %t.36
// RUN: %vrc-opt --verify-each --vrc-finalize-udon-host-storage %t.input28 > %t.37
// RUN: %FileCheck %s --check-prefix=REGISTEREDFIT '--implicit-check-not=vrc.host_storage_pressure_request' < %t.37
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 38 < %t.input23 > %t.input38
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-fit-host-storage-capacity %t.input38 > %t.38.stdout 2> %t.38.stderr
// RUN: %FileCheck %s --check-prefix=ERROR38 < %t.38.stderr
// RUN: not %vrc-opt --vrc-fit-host-storage-capacity %t.input3 > %t.39.stdout 2> %t.39.stderr
// RUN: %FileCheck %s --check-prefix=ERROR39 < %t.39.stderr
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t.40
// RUN: %FileCheck %s --check-prefix=PREVIOUS < %t.40
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses %s > %t.41
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 42 < %S/Inputs/host-backend-literal-dispatch-input-4.mlir > %t.input42
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses %t.input42 > %t.42
// RUN: %vrc-opt --vrc-measure-host-storage-capacity %t.42 > %t.43
// RUN: %FileCheck %s --check-prefix=REDUCTION < %t.43
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 44 < %t.41 > %t.input44
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input44 > %t.44.stdout 2> %t.44.stderr
// RUN: %FileCheck %s --check-prefix=ERROR44 < %t.44.stderr
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-backend-literal-dispatch-input-45.mlir > %t.45.stdout 2> %t.45.stderr
// RUN: %FileCheck %s --check-prefix=ERROR45 < %t.45.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 46 < %t.41 > %t.input46
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input46 > %t.46.stdout 2> %t.46.stderr
// RUN: %FileCheck %s --check-prefix=ERROR46 < %t.46.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 47 < %t.41 > %t.input47
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input47 > %t.47.stdout 2> %t.47.stderr
// RUN: %FileCheck %s --check-prefix=ERROR47 < %t.47.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 48 < %t.41 > %t.input48
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input48 > %t.48.stdout 2> %t.48.stderr
// RUN: %FileCheck %s --check-prefix=ERROR48 < %t.48.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 49 < %t.41 > %t.input49
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input49 > %t.49.stdout 2> %t.49.stderr
// RUN: %FileCheck %s --check-prefix=ERROR49 < %t.49.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-dispatch-variants.json 50 < %t.41 > %t.input50
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input50 > %t.50.stdout 2> %t.50.stderr
// RUN: %FileCheck %s --check-prefix=ERROR50 < %t.50.stderr

// SELECTED-DAG: vrc.host_literal_selected_placement_version = 1 : i32
// SELECTED-DAG: vrc.host_storage_selection
// SELECTED-DAG: guaranteed_resident_slot_savings = 2 : i32
// SELECTED-DAG: literal_key = "SystemInt32:0x16"
// SELECTED-DAG: literal_key = "SystemInt32:0x21"
// SELECTED-DAG: vrc.host_literal_selected_placements = [
// SELECTED-DAG: placement = "rematerialized"
// STORAGE: vrc.host_literal_selected_placements = [
// CANDIDATE: {{^}}
// UNTOUCHED-DAG: vrc.async_spill_slots = "sentinel"
// ERROR5: error: invalid Host storage pressure request
// ERROR6: error: invalid Host storage pressure request
// ERROR7: error: invalid Host storage pressure request
// ERROR8: error: Host storage pressure requires 3 resident slots but only 2 are safely selectable
// ERROR9: error: Host storage pressure selection already has an output
// MATERIALIZEX1-COUNT-2: "udonhl.literal_materialize"
// MATERIALIZEX1-NOT: "udonhl.literal_materialize"
// LOWER: {{^}}
// RETAIN: {{^}}
// CANDIDATELOWER-DAG: __vrc_shared_r_SystemInt32_1
// CANDIDATELOWER-DAG: __vrc_shared_r_SystemInt32_0
// CANDIDATELOWER-DAG: __vrc_shared_r_SystemInt32_2
// CANDIDATELOWER-DAG: initial = "33"
// ERROR14: error: invalid direct color allocation
// SEEDLESS-DAG: kind = "rematerialization_seed"
// SYNTHSEED-DAG: initial = "6"
// MEASURESELECTED-DAG: "udonhl.literal_materialize"
// MEASURESELECTED-DAG: address_count = 38 : i64
// MEASURESELECTED-DAG: required_reduction = 0 : i64
// MEASURESELECTED-DAG: fits = true
// MEASURECANDIDATE-DAG: address_count = 39 : i64
// MEASURECANDIDATE-DAG: required_reduction = 1 : i64
// MEASURECANDIDATE-DAG: fits = false
// NORMAL-DAG: udonasm.data
// ERROR22: error: Udon program requires 39 heap/extern addresses after constant materialization; limit is 38 (data=32, externs=7, fixed=5, scalar_registers=3, async_persistent=0, typed_global_arrays=0, constants=11, other=13, constant_types={SystemInt32:11}, other_types={SystemBoolean:3,SystemInt32:1,SystemString:1,SystemUInt32:1,UnityEngineRenderTexture:4,UnityEngineTexture:1,UnityEngineTexture2D:2})
// FIT-DAG: vrc.async_spill_slots = "sentinel"
// FITX1-COUNT-2: "udonhl.literal_materialize"
// FITX1-NOT: "udonhl.literal_materialize"
// FIT-DAG: attempt_count = 2 : i32
// FIT-DAG: final_address_count = 38 : i64
// FIT-DAG: requested_resident_slot_savings = 2 : i32
// FIT-DAG: expected_address_count = 38 : i64
// VERIFIED-DAG: address_count = 38 : i64
// VERIFIED-DAG: fits = true
// VERIFIED-DAG: required_reduction = 0 : i64
// FINAL-DAG: udonasm.storage_report =
// FINAL-DAG: data_slot_capacity = 38 : i64
// ALREADYFIT-DAG: attempt_count = 0 : i32
// ALREADYFIT-DAG: requested_resident_slot_savings = 0 : i32
// ERROR30: error: invalid Host storage capacity fit report
// ERROR31: error: invalid Host storage capacity fit report
// ERROR32: error: invalid Host storage capacity fit report
// ERROR33: error: invalid or stale Host scalar lowering plan
// ERROR34: error: invalid or stale Host scalar lowering plan
// REGISTERED-DAG: vrc.host_storage_capacity_fit
// REGISTERED-DAG: vrc.host_storage_capacity_verification
// REGISTERED-DAG: udonasm.storage_report
// REGISTEREDFIT: {{^}}
// ERROR38: error: Host storage pressure requires 3 resident slots but only 2 are safely selectable
// ERROR38: error: failed to prepare Host storage selection attempt
// ERROR39: error: Host storage capacity fitting requires pristine post-discovery IR
// PREVIOUS-DAG: initial = "22"
// REDUCTION-DAG: vrc.host_storage_capacity_measurement
// REDUCTION-DAG: data_slot_capacity = 1 : i64
// ERROR44: error: explicit static-resource indices require Host backend literal exposure version 1
// ERROR45: error: incomplete static-resource index coverage
// ERROR46: error: static-resource index literal disagrees with resource identity
// ERROR47: error: static-resource index is not a generated Host backend literal
// ERROR48: error: static-resource index is not a generated Host backend literal
// ERROR49: error: static-resource compatibility identity disagrees with resource provenance
// ERROR50: error: static-resource index references a non-static resource

module attributes {
  vrc.host_stage = "udonhl",
  vrc.host_storage_pressure_request = {
    schema_version = 1 : i32,
    measured_data_slots = 3 : i32,
    data_slot_capacity = 1 : i32,
    required_resident_slot_savings = 2 : i32
  },
  vrc.unity_buffer_pool = [
    {id = 1 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_output"},
    {id = 2 : i32, logical_bytes = 4 : i32, heap_slot = "__udoncl_output_2"}
  ]
} {
  func.func @entry() attributes {vrc.export_id = 71 : i32} {
    return
  }
  func.func private @dispatch_static_read() {
    %id = arith.constant 1 : i32
    %bytes = arith.constant 4 : i32
    %seed6 = arith.constant 6 : i32
    %output, %status = vrc.buffer_alloc %id, %bytes {
      format = "rgba8_unorm", usage = "storage"
    } : (i32, i32) -> (!vrc.buffer, i32)
    %weight = "vrc.static_buffer"() {
      byte_size = 4 : i32, resource_id = 22 : i32
    } : () -> !vrc.buffer
    %desc = vrc.dispatch_desc_create {
      kernel_id = 1 : i32, scalar_kinds = []
    } : () -> !vrc.dispatch_desc
    %event = vrc.dispatch %desc(%weight, %output) {
      argument_kinds = ["buffer", "buffer"],
      resource_accesses = ["read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 1, 1, 1>,
      kernel_id = 1 : i32,
      local_size = array<i32: 1, 1, 1>,
      vrc.static_kernel_binding_snapshot = {
        kernel_id = 1 : i32,
        resources = [
          {access = "read", kind = "static_tensor", operand_index = 0 : i32, resource_id = 22 : i32},
          {access = "write", kind = "allocation", operand_index = 1 : i32, resource_id = 1 : i32}
        ],
        scalars = [], schema_version = 1 : i32
      },
      vrc.unity_dispatch_material_slot = "__udoncl_kernel_material_1",
      vrc.unity_output_resource_index = 1 : i32,
      vrc.unity_resource_heap_slots = ["", "__udoncl_output"],
      vrc.unity_static_tensor_ids = [22 : i32, -1 : i32]
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }
  func.func private @dispatch_static_read_second() {
    %id = arith.constant 2 : i32
    %bytes = arith.constant 4 : i32
    %output, %status = vrc.buffer_alloc %id, %bytes {
      format = "rgba8_unorm", usage = "storage"
    } : (i32, i32) -> (!vrc.buffer, i32)
    %weight = "vrc.static_buffer"() {
      byte_size = 4 : i32, resource_id = 33 : i32
    } : () -> !vrc.buffer
    %desc = vrc.dispatch_desc_create {
      kernel_id = 2 : i32, scalar_kinds = []
    } : () -> !vrc.dispatch_desc
    %event = vrc.dispatch %desc(%weight, %output) {
      argument_kinds = ["buffer", "buffer"],
      resource_accesses = ["read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 1, 1, 1>,
      kernel_id = 2 : i32,
      local_size = array<i32: 1, 1, 1>,
      vrc.static_kernel_binding_snapshot = {
        kernel_id = 2 : i32,
        resources = [
          {access = "read", kind = "static_tensor", operand_index = 0 : i32, resource_id = 33 : i32},
          {access = "write", kind = "allocation", operand_index = 1 : i32, resource_id = 2 : i32}
        ],
        scalars = [], schema_version = 1 : i32
      },
      vrc.unity_dispatch_material_slot = "__udoncl_kernel_material_2",
      vrc.unity_output_resource_index = 1 : i32,
      vrc.unity_resource_heap_slots = ["", "__udoncl_output_2"],
      vrc.unity_static_tensor_ids = [33 : i32, -1 : i32]
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }
}
