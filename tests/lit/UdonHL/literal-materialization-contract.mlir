// RUN: %vrc-opt %s > %t.0
// RUN: %FileCheck %s --check-prefix=CASE0 < %t.0
// RUN: %vrc-opt %S/Inputs/literal-materialization-contract-input-1.mlir > %t.1
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 2 < %S/Inputs/literal-materialization-contract-input-1.mlir > %t.input2
// RUN: %vrc-opt %t.input2 > %t.2
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 3 < %S/Inputs/literal-materialization-contract-input-1.mlir > %t.input3
// RUN: %vrc-opt %t.input3 > %t.3
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 4 < %S/Inputs/literal-materialization-contract-input-1.mlir > %t.input4
// RUN: %vrc-opt %t.input4 > %t.4
// RUN: %vrc-opt %S/Inputs/literal-materialization-contract-input-5.mlir > %t.5
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 6 < %t.input3 > %t.input6
// RUN: %vrc-opt %t.input6 > %t.6
// RUN: %vrc-opt %S/Inputs/literal-materialization-contract-input-7.mlir > %t.7
// RUN: %vrc-opt %S/Inputs/literal-materialization-contract-input-8.mlir > %t.8
// RUN: %vrc-opt %S/Inputs/literal-materialization-contract-input-9.mlir > %t.9
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 10 < %s > %t.input10
// RUN: not %vrc-opt %t.input10 > %t.10.stdout 2> %t.10.stderr
// RUN: %FileCheck %s --check-prefix=ERROR10 < %t.10.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 11 < %s > %t.input11
// RUN: not %vrc-opt %t.input11 > %t.11.stdout 2> %t.11.stderr
// RUN: %FileCheck %s --check-prefix=ERROR11 < %t.11.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 12 < %s > %t.input12
// RUN: not %vrc-opt %t.input12 > %t.12.stdout 2> %t.12.stderr
// RUN: %FileCheck %s --check-prefix=ERROR12 < %t.12.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 13 < %s > %t.input13
// RUN: not %vrc-opt %t.input13 > %t.13.stdout 2> %t.13.stderr
// RUN: %FileCheck %s --check-prefix=ERROR13 < %t.13.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 14 < %s > %t.input14
// RUN: not %vrc-opt %t.input14 > %t.14.stdout 2> %t.14.stderr
// RUN: %FileCheck %s --check-prefix=ERROR14 < %t.14.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 15 < %s > %t.input15
// RUN: not %vrc-opt %t.input15 > %t.15.stdout 2> %t.15.stderr
// RUN: %FileCheck %s --check-prefix=ERROR15 < %t.15.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 16 < %s > %t.input16
// RUN: not %vrc-opt %t.input16 > %t.16.stdout 2> %t.16.stderr
// RUN: %FileCheck %s --check-prefix=ERROR16 < %t.16.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 17 < %s > %t.input17
// RUN: not %vrc-opt %t.input17 > %t.17.stdout 2> %t.17.stderr
// RUN: %FileCheck %s --check-prefix=ERROR17 < %t.17.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 18 < %s > %t.input18
// RUN: not %vrc-opt %t.input18 > %t.18.stdout 2> %t.18.stderr
// RUN: %FileCheck %s --check-prefix=ERROR18 < %t.18.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 19 < %s > %t.input19
// RUN: not %vrc-opt %t.input19 > %t.19.stdout 2> %t.19.stderr
// RUN: %FileCheck %s --check-prefix=ERROR19 < %t.19.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 20 < %s > %t.input20
// RUN: not %vrc-opt %t.input20 > %t.20.stdout 2> %t.20.stderr
// RUN: %FileCheck %s --check-prefix=ERROR20 < %t.20.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 21 < %t.input20 > %t.input21
// RUN: not %vrc-opt %t.input21 > %t.21.stdout 2> %t.21.stderr
// RUN: %FileCheck %s --check-prefix=ERROR21 < %t.21.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 22 < %s > %t.input22
// RUN: not %vrc-opt %t.input22 > %t.22.stdout 2> %t.22.stderr
// RUN: %FileCheck %s --check-prefix=ERROR22 < %t.22.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 23 < %s > %t.input23
// RUN: not %vrc-opt %t.input23 > %t.23.stdout 2> %t.23.stderr
// RUN: %FileCheck %s --check-prefix=ERROR23 < %t.23.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 24 < %s > %t.input24
// RUN: not %vrc-opt %t.input24 > %t.24.stdout 2> %t.24.stderr
// RUN: %FileCheck %s --check-prefix=ERROR24 < %t.24.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 25 < %s > %t.input25
// RUN: not %vrc-opt %t.input25 > %t.25.stdout 2> %t.25.stderr
// RUN: %FileCheck %s --check-prefix=ERROR25 < %t.25.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 26 < %t.input25 > %t.input26
// RUN: not %vrc-opt %t.input26 > %t.26.stdout 2> %t.26.stderr
// RUN: %FileCheck %s --check-prefix=ERROR26 < %t.26.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 27 < %t.input25 > %t.input27
// RUN: not %vrc-opt %t.input27 > %t.27.stdout 2> %t.27.stderr
// RUN: %FileCheck %s --check-prefix=ERROR27 < %t.27.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/literal-materialization-contract-variants.json 28 < %s > %t.input28
// RUN: not %vrc-opt %t.input28 > %t.28.stdout 2> %t.28.stderr
// RUN: %FileCheck %s --check-prefix=ERROR28 < %t.28.stderr

// CASE0-DAG: "udonhl.literal_materialize"
// CASE0-DAG: recipe = "rematerialize_i32"
// CASE0-DAG: storage_domain = "writable"
// ERROR10: error: 'udonhl.literal_materialize' op literal key or physical type is not canonical
// ERROR11: error: 'udonhl.literal_materialize' op literal key or physical type is not canonical
// ERROR12: error: 'udonhl.literal_materialize' op requires a nonnegative writable storage color
// ERROR13: error: 'udonhl.literal_materialize' op requires a nonnegative writable storage color
// ERROR14: error: 'udonhl.literal_materialize' op generated_version must be 1
// ERROR15: error: 'udonhl.literal_materialize' op unsupported literal materialization recipe
// ERROR16: error: 'udonhl.literal_materialize' op instance_id must be nonempty
// ERROR17: error: 'udonhl.literal_materialize' op rematerialize_i32 requires a SystemInt32 literal and no helper scratch
// ERROR18: error: 'udonhl.literal_materialize' op seed binding is noncanonical or aliases a seed
// ERROR19: error: 'udonhl.literal_materialize' op seed binding is noncanonical or aliases a seed
// ERROR20: error: 'udonhl.literal_materialize' op seed binding is noncanonical or aliases a seed
// ERROR21: error: 'udonhl.literal_materialize' op seed binding is noncanonical or aliases a seed
// ERROR22: error: 'udonhl.literal_materialize' op seed binding is noncanonical or aliases a seed
// ERROR23: error: 'udonhl.literal_materialize' op seed binding is noncanonical or aliases a seed
// ERROR24: error: expected attribute value
// ERROR25: error: 'udonhl.literal_materialize' op required_externs do not match the selected recipe
// ERROR26: error: 'udonhl.literal_materialize' op required_externs do not match the selected recipe
// ERROR27: error: 'udonhl.literal_materialize' op required_externs do not match the selected recipe
// ERROR28: error: use of value '%value' expects different type than prior uses: 'i32' vs 'i64'

module {
  func.func @selected_literal() -> i32 {
    %value = "udonhl.literal_materialize"() <{
      color = 0 : i32,
      generated_version = 1 : i32,
      helper_scratch = 0 : i32,
      instance_id = "function:selected_literal:consumer:0:literal:SystemInt32:0x16",
      literal = 22 : i32,
      literal_key = "SystemInt32:0x16",
      physical_type = "SystemInt32",
      recipe = "rematerialize_i32",
      required_externs = [
        "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__SystemInt32",
        "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__SystemInt32"
      ],
      seed_bindings = [
        {color = 0 : i32, literal_key = "SystemInt32:0x1", physical_type = "SystemInt32", storage_domain = "resident"},
        {color = 1 : i32, literal_key = "SystemInt32:0x4", physical_type = "SystemInt32", storage_domain = "resident"},
        {color = 2 : i32, literal_key = "SystemInt32:0x6", physical_type = "SystemInt32", storage_domain = "resident"}
      ],
      storage_domain = "writable"
    }> : () -> i32
    return %value : i32
  }
}
