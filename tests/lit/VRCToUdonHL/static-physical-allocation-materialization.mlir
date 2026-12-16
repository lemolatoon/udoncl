// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-plan-static-physical-allocation-specialization,vrc-specialize-static-physical-allocation-paths,vrc-materialize-static-physical-allocations,vrc-materialize-static-physical-allocations) --split-input-file %S/Inputs/static-physical-allocation-specialization-plan.mlir > %t
// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-plan-static-physical-allocation-specialization,vrc-specialize-static-physical-allocation-paths,vrc-materialize-static-physical-allocations,vrc-materialize-static-physical-allocations) --split-input-file %S/Inputs/static-physical-allocation-specialization-plan.mlir > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t
// RUN: %FileCheck %s --check-prefix=COUNT2 < %t
// RUN: %FileCheck %s --check-prefix=COUNT3 < %t
// RUN: %FileCheck %s --check-prefix=COUNT4 < %t
// RUN: %FileCheck %s --check-prefix=COUNT5 < %t
// RUN: %FileCheck %s --check-prefix=COUNT6 < %t

// CHECK-DAG: call @create(
// CHECK-DAG: arith.constant 0 : i32
// COUNT1-COUNT-3: vrc.static_physical_allocation_materialization
// COUNT1-NOT: vrc.static_physical_allocation_materialization
// COUNT2-COUNT-1: materialized_count = 2 : i32
// COUNT2-NOT: materialized_count = 2 : i32
// COUNT3-COUNT-2: materialized_count = 0 : i32
// COUNT3-NOT: materialized_count = 0 : i32
// COUNT4-COUNT-2: "vrc.assigned_buffer"
// COUNT4-NOT: "vrc.assigned_buffer"
// COUNT5-NOT: vrc.static_physical_allocation_assignment
// COUNT6-COUNT-3: vrc.buffer_alloc
// COUNT6-NOT: vrc.buffer_alloc
