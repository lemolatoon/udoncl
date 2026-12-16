// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses %s > %t.0
// RUN: %FileCheck %s --check-prefix=EXPOSE < %t.0
// RUN: %FileCheck %s --check-prefix=EXPOSEX1 < %t.0
// RUN: %FileCheck %s --check-prefix=EXPOSEX2 < %t.0
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses %t.0 > %t.1
// RUN: diff %t.0 %t.1
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses %S/Inputs/host-backend-literal-exposure-input-2.mlir > %t.2
// RUN: %FileCheck %s --check-prefix=BOUND < %t.2
// RUN: %FileCheck %s --check-prefix=BOUNDX1 < %t.2
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-exposure-variants.json 3 < %S/Inputs/host-backend-literal-exposure-input-2.mlir > %t.input3
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses %t.input3 > %t.3.stdout 2> %t.3.stderr
// RUN: %FileCheck %s --check-prefix=ERROR3 < %t.3.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-exposure-variants.json 4 < %s > %t.input4
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses %t.input4 > %t.4.stdout 2> %t.4.stderr
// RUN: %FileCheck %s --check-prefix=ERROR4 < %t.4.stderr
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization %s > %t.5
// RUN: %FileCheck %s --check-prefix=INVENTORY '--implicit-check-not=:static_resource:' < %t.5
// RUN: %FileCheck %s --check-prefix=INVENTORYX1 < %t.5
// RUN: %FileCheck %s --check-prefix=INVENTORYX2 < %t.5
// RUN: %vrc-opt --vrc-expose-host-backend-literal-uses --vrc-discover-host-rematerialization --vrc-allocate-host-storage %s > %t.6
// RUN: %FileCheck %s --check-prefix=ALLOCATED < %t.6
// RUN: %vrc-opt --vrc-discover-host-rematerialization %s > %t.7
// RUN: %FileCheck %s --check-prefix=LEGACY '--implicit-check-not=value_role = "static_resource_index"' < %t.7
// RUN: %FileCheck %s --check-prefix=LEGACYX1 < %t.7
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-exposure-variants.json 8 < %s > %t.input8
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses %t.input8 > %t.8.stdout 2> %t.8.stderr
// RUN: %FileCheck %s --check-prefix=ERROR8 < %t.8.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-exposure-variants.json 9 < %s > %t.input9
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses %t.input9 > %t.9.stdout 2> %t.9.stderr
// RUN: %FileCheck %s --check-prefix=ERROR9 < %t.9.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-exposure-variants.json 10 < %t.input8 > %t.input10
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses %t.input10 > %t.10.stdout 2> %t.10.stderr
// RUN: %FileCheck %s --check-prefix=ERROR10 < %t.10.stderr
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses %S/Inputs/host-backend-literal-exposure-input-11.mlir > %t.11.stdout 2> %t.11.stderr
// RUN: %FileCheck %s --check-prefix=ERROR11 < %t.11.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-exposure-variants.json 12 < %t.0 > %t.input12
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses %t.input12 > %t.12.stdout 2> %t.12.stderr
// RUN: %FileCheck %s --check-prefix=ERROR12 < %t.12.stderr
// RUN: %python %S/../VRCToUdonHL/Inputs/mutate-storage-fixture.py %S/Inputs/host-backend-literal-exposure-variants.json 13 < %t.0 > %t.input13
// RUN: not %vrc-opt --vrc-expose-host-backend-literal-uses %t.input13 > %t.13.stdout 2> %t.13.stderr
// RUN: %FileCheck %s --check-prefix=ERROR13 < %t.13.stderr

// EXPOSE-DAG: vrc.host_backend_literal_use_version = 1 : i32
// EXPOSE-DAG: static_indices(%c4_i32, %c9_i32)
// EXPOSE-DAG: static_resource_positions = array<i32: 0, 2>
// EXPOSEX1-COUNT-2: vrc.host_literal_role = "static_resource_index"
// EXPOSEX1-NOT: vrc.host_literal_role = "static_resource_index"
// EXPOSEX2-COUNT-2: vrc.host_literal_generated_version = 1 : i32
// EXPOSEX2-NOT: vrc.host_literal_generated_version = 1 : i32
// BOUND-DAG: static_indices(%c4_i32, %c9_i32)
// BOUNDX1-COUNT-2: vrc.host_literal_role = "static_resource_index"
// BOUNDX1-NOT: vrc.host_literal_role = "static_resource_index"
// ERROR3: error: static tensor snapshot has neither SSA nor bound provenance
// ERROR4: error: static tensor snapshot resource id 4 does not match bound compatibility identity 5 at resource 0
// INVENTORY-DAG: vrc.host_literal_use_site_version = 3 : i32
// INVENTORY-DAG: kind = "rematerialization_seed"
// INVENTORY-DAG: resource_index = 0 : i32
// INVENTORY-DAG: resource_index = 2 : i32
// INVENTORYX1-COUNT-2: value_role = "static_resource_index"
// INVENTORYX1-NOT: value_role = "static_resource_index"
// INVENTORYX2-COUNT-2: kind = "static_resource_index"
// INVENTORYX2-NOT: kind = "static_resource_index"
// ALLOCATED: vrc.host_literal_allocations
// LEGACY: {{^}}
// LEGACYX1-COUNT-2: kind = "static_tensor_index"
// LEGACYX1-NOT: kind = "static_tensor_index"
// ERROR8: error: static tensor snapshot resource id does not match its operand
// ERROR9: error: static tensor dispatch resource must be read
// ERROR10: error: invalid static kernel binding snapshot
// ERROR11: error: unsupported Host backend literal use version
// ERROR12: error: generated static resource index literal is stale
// ERROR13: error: unversioned static resource index operands are not allowed

module {
  func.func @run(%dynamic: !vrc.buffer) {
    %static0 = "vrc.static_buffer"() <{byte_size = 16 : i32, resource_id = 4 : i32}> : () -> !vrc.buffer
    %static1 = "vrc.static_buffer"() <{byte_size = 32 : i32, resource_id = 9 : i32}> : () -> !vrc.buffer
    %descriptor0 = vrc.dispatch_desc_create {kernel_id = 7 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %event0 = vrc.dispatch %descriptor0(%static0, %dynamic, %static1) {argument_kinds = ["buffer", "buffer", "buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 7 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["read", "write", "read"], vrc.static_kernel_binding_snapshot = {kernel_id = 7 : i32, resources = [{access = "read", kind = "static_tensor", operand_index = 2 : i32, resource_id = 9 : i32}, {access = "write", kind = "allocation", operand_index = 1 : i32, resource_id = 2 : i32}, {access = "read", kind = "static_tensor", operand_index = 0 : i32, resource_id = 4 : i32}], scalars = [], schema_version = 1 : i32}, vrc.unity_static_tensor_ids = [4 : i32, -1 : i32, 9 : i32]} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %descriptor1 = vrc.dispatch_desc_create {kernel_id = 8 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %event1 = vrc.dispatch %descriptor1(%dynamic) {argument_kinds = ["buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 8 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["write"], vrc.static_kernel_binding_snapshot = {kernel_id = 8 : i32, resources = [{access = "write", kind = "allocation", operand_index = 0 : i32, resource_id = 2 : i32}], scalars = [], schema_version = 1 : i32}, vrc.unity_static_tensor_ids = [-1 : i32]} : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    return
  }
}
