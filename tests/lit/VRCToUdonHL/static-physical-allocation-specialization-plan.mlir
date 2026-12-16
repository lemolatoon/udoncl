// RUN: %vrc-opt --vrc-plan-static-physical-allocation-specialization --split-input-file %S/Inputs/static-physical-allocation-specialization-plan.mlir > %t
// RUN: %vrc-opt --vrc-plan-static-physical-allocation-specialization --split-input-file %S/Inputs/static-physical-allocation-specialization-plan.mlir > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t
// RUN: %FileCheck %s --check-prefix=COUNT2 < %t
// RUN: %FileCheck %s --check-prefix=COUNT3 < %t
// RUN: %FileCheck %s --check-prefix=COUNT4 < %t

// CHECK-DAG: blocker_count = 0 : i32
// CHECK-DAG: candidate_count = 2 : i32
// CHECK-DAG: planned_count = 2 : i32
// CHECK-DAG: resource_id = 0 : i32
// CHECK-DAG: resource_id = 1 : i32
// CHECK-DAG: texture_id = 1 : i32
// CHECK-DAG: texture_id = 2 : i32
// CHECK-DAG: callee = @create, caller = @root, occurrence = 0 : i32
// CHECK-DAG: callee = @physical, caller = @create, occurrence = 0 : i32
// COUNT1-COUNT-3: vrc.static_physical_allocation_specialization_plan
// COUNT1-NOT: vrc.static_physical_allocation_specialization_plan
// COUNT2-COUNT-2: blocker_count = 1 : i32
// COUNT2-NOT: blocker_count = 1 : i32
// COUNT3-COUNT-2: candidate_count = 1 : i32
// COUNT3-NOT: candidate_count = 1 : i32
// COUNT4-COUNT-2: planned_count = 0 : i32
// COUNT4-NOT: planned_count = 0 : i32
