// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %s > %t.0
// RUN: %FileCheck %s --check-prefix=CASE0 '--implicit-check-not=udonhl.literal_materialize' < %t.0
// RUN: %FileCheck %s --check-prefix=CASE0X1 < %t.0
// RUN: %FileCheck %s --check-prefix=CASE0X2 < %t.0
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-1.mlir > %t.1
// RUN: %FileCheck %s --check-prefix=CASE1 '--implicit-check-not=udonhl.literal_materialize' < %t.1
// RUN: %FileCheck %s --check-prefix=CASE1X1 < %t.1
// RUN: %FileCheck %s --check-prefix=CASE1X2 < %t.1
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-2.mlir > %t.2
// RUN: %FileCheck %s --check-prefix=CASE2 '--implicit-check-not=udonhl.literal_materialize' < %t.2
// RUN: %FileCheck %s --check-prefix=CASE2X1 < %t.2
// RUN: %FileCheck %s --check-prefix=CASE2X2 < %t.2
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-3.mlir > %t.3
// RUN: %FileCheck %s --check-prefix=CASE3 '--implicit-check-not=udonhl.literal_materialize' < %t.3
// RUN: %FileCheck %s --check-prefix=CASE3X1 < %t.3
// RUN: %FileCheck %s --check-prefix=CASE3X2 < %t.3
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-4.mlir > %t.4
// RUN: %FileCheck %s --check-prefix=CASE4 '--implicit-check-not=udonhl.literal_materialize' < %t.4
// RUN: %FileCheck %s --check-prefix=CASE4X1 < %t.4
// RUN: %FileCheck %s --check-prefix=CASE4X2 < %t.4
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-5.mlir > %t.5
// RUN: %FileCheck %s --check-prefix=CASE5 '--implicit-check-not=udonhl.literal_materialize' < %t.5
// RUN: %FileCheck %s --check-prefix=CASE5X1 < %t.5
// RUN: %FileCheck %s --check-prefix=CASE5X2 < %t.5
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-6.mlir > %t.6
// RUN: %FileCheck %s --check-prefix=CASE6 '--implicit-check-not=udonhl.literal_materialize' < %t.6
// RUN: %FileCheck %s --check-prefix=CASE6X1 < %t.6
// RUN: %FileCheck %s --check-prefix=CASE6X2 < %t.6
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-7.mlir > %t.7
// RUN: %FileCheck %s --check-prefix=CASE7 '--implicit-check-not=udonhl.literal_materialize' < %t.7
// RUN: %FileCheck %s --check-prefix=CASE7X1 < %t.7
// RUN: %FileCheck %s --check-prefix=CASE7X2 < %t.7
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-8.mlir > %t.8
// RUN: %FileCheck %s --check-prefix=CASE8 '--implicit-check-not=udonhl.literal_materialize' < %t.8
// RUN: %FileCheck %s --check-prefix=CASE8X1 < %t.8
// RUN: %FileCheck %s --check-prefix=CASE8X2 < %t.8
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-3.mlir > %t.9
// RUN: diff %t.3 %t.9
// RUN: %FileCheck %s --check-prefix=CASE9 '--implicit-check-not=initial = "22"' < %t.9
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-literal-materialization-variants.json 10 < %S/Inputs/host-literal-materialization-input-3.mlir > %t.input10
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.input10 > %t.10.stdout 2> %t.10.stderr
// RUN: %FileCheck %s --check-prefix=ERROR10 < %t.10.stderr
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-11.mlir > %t.11
// RUN: %FileCheck %s --check-prefix=CASE11 < %t.11
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-3.mlir > %t.12
// RUN: diff %t.9 %t.12
// RUN: not %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/Inputs/host-literal-materialization-input-13.mlir > %t.13.stdout 2> %t.13.stderr
// RUN: %FileCheck %s --check-prefix=ERROR13 < %t.13.stderr

// CASE0-DAG: name = "__vrc_shared_r_SystemInt32_7"
// CASE0-DAG: name = "__vrc_resident_SystemInt32_0"
// CASE0X1-NOT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE0X2-NOT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE1-DAG: name = "__vrc_shared_r_SystemInt32_7"
// CASE1-DAG: name = "__vrc_resident_SystemInt32_0"
// CASE1X1-NOT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE1X2-NOT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE2-DAG: name = "__vrc_shared_r_SystemInt32_7"
// CASE2-DAG: name = "__vrc_resident_SystemInt32_0"
// CASE2-DAG: name = "__vrc_resident_SystemInt32_1"
// CASE2X1-COUNT-1: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE2X1-NOT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE2X2-NOT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE3-DAG: name = "__vrc_shared_r_SystemInt32_7"
// CASE3-DAG: name = "__vrc_resident_SystemInt32_0"
// CASE3-DAG: name = "__vrc_resident_SystemInt32_1"
// CASE3-DAG: name = "__vrc_resident_SystemInt32_2"
// CASE3X1-COUNT-1: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE3X1-NOT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE3X2-COUNT-1: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE3X2-NOT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE4-DAG: name = "__vrc_shared_r_SystemInt32_7"
// CASE4-DAG: name = "__vrc_resident_SystemInt32_0"
// CASE4-DAG: name = "__vrc_resident_SystemInt32_1"
// CASE4-DAG: name = "__vrc_resident_SystemInt32_2"
// CASE4X1-COUNT-1: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE4X1-NOT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE4X2-COUNT-1: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE4X2-NOT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE5-DAG: name = "__vrc_shared_r_SystemInt32_7"
// CASE5-DAG: name = "__vrc_resident_SystemInt32_0"
// CASE5-DAG: name = "__vrc_resident_SystemInt32_1"
// CASE5X1-COUNT-7: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE5X1-NOT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE5X2-COUNT-7: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE5X2-NOT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE6-DAG: name = "__vrc_shared_r_SystemInt32_7"
// CASE6-DAG: name = "__vrc_resident_SystemInt32_0"
// CASE6-DAG: name = "__vrc_resident_SystemInt32_1"
// CASE6-DAG: name = "__vrc_resident_SystemInt32_2"
// CASE6X1-COUNT-7: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE6X1-NOT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE6X2-COUNT-7: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE6X2-NOT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE7-DAG: name = "__vrc_shared_r_SystemInt32_7"
// CASE7-DAG: name = "__vrc_resident_SystemInt32_0"
// CASE7-DAG: name = "__vrc_resident_SystemInt32_1"
// CASE7X1-COUNT-7: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE7X1-NOT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE7X2-NOT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE8-DAG: name = "__vrc_shared_r_SystemInt32_7"
// CASE8-DAG: name = "__vrc_resident_SystemInt32_0"
// CASE8-DAG: name = "__vrc_resident_SystemInt32_1"
// CASE8-DAG: name = "__vrc_resident_SystemInt32_2"
// CASE8X1-COUNT-7: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE8X1-NOT: udonasm.extern "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32"
// CASE8X2-COUNT-7: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE8X2-NOT: udonasm.extern "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
// CASE9: {{^}}
// ERROR10: error: resident seed SystemInt32:0x6 has no Udon heap slot
// CASE11-DAG: name = "__vrc_shared_r_SystemInt32_7"
// CASE11-DAG: name = "__vrc_shared_r_SystemInt32_8"
// ERROR13: error: invalid direct color allocation

module attributes {
  vrc.async_stage = "udon-static-v1",
  vrc.host_direct_color_allocations = [],
  vrc.host_literal_allocation_version = 1 : i32,
  vrc.host_literal_allocations = [{color = 0 : i32, key_id = "SystemInt32:0x0", physical_type = "SystemInt32", placement = "resident_shared"}],
  vrc.host_stage = "udonhl",
  vrc.host_writable_allocation_version = 2 : i32
} {
  func.func @materialize() -> i32 attributes {vrc.export_id = 91 : i32} {
    %seed0 = arith.constant 0 : i32
    %value = "udonhl.literal_materialize"() <{
      color = 7 : i32,
      generated_version = 1 : i32,
      helper_scratch = 0 : i32,
      instance_id = "test:i32:0",
      literal = 0 : i32,
      literal_key = "SystemInt32:0x0",
      physical_type = "SystemInt32",
      recipe = "rematerialize_i32",
      required_externs = [],
      seed_bindings = [{color = 0 : i32, literal_key = "SystemInt32:0x0", physical_type = "SystemInt32", storage_domain = "resident"}],
      storage_domain = "writable"
    }> : () -> i32
    return %value : i32
  }
}
