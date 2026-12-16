// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-plan-static-physical-allocation-specialization,vrc-specialize-static-physical-allocation-paths,vrc-specialize-static-physical-allocation-paths) --split-input-file %S/Inputs/static-physical-allocation-specialization-plan.mlir > %t
// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-plan-static-physical-allocation-specialization,vrc-specialize-static-physical-allocation-paths,vrc-specialize-static-physical-allocation-paths) --split-input-file %S/Inputs/static-physical-allocation-specialization-plan.mlir > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t
// RUN: %FileCheck %s --check-prefix=COUNT2 < %t
// RUN: %FileCheck %s --check-prefix=COUNT3 < %t
// RUN: %FileCheck %s --check-prefix=COUNT4 < %t
// RUN: %FileCheck %s --check-prefix=COUNT5 < %t
// RUN: %FileCheck %s --check-prefix=COUNT6 < %t

// CHECK-DAG: create.__udoncl_phys_r0_f0
// CHECK-DAG: physical.__udoncl_phys_r0_f1
// CHECK-DAG: create.__udoncl_phys_r1_f0
// CHECK-DAG: physical.__udoncl_phys_r1_f1
// CHECK-DAG: cloned_function_count = 4 : i32
// CHECK-DAG: rewritten_call_count = 4 : i32
// CHECK-DAG: annotated_sink_count = 2 : i32
// CHECK-DAG: call @create(
// COUNT1-COUNT-2: vrc.static_physical_allocation_assignment
// COUNT1-NOT: vrc.static_physical_allocation_assignment
// COUNT2-COUNT-1: specialized_context_count = 2 : i32
// COUNT2-NOT: specialized_context_count = 2 : i32
// COUNT3-COUNT-3: vrc.async_effect = "may_suspend"
// COUNT3-NOT: vrc.async_effect = "may_suspend"
// COUNT4-COUNT-1: vrc.llvm_function
// COUNT4-NOT: vrc.llvm_function
// COUNT5-COUNT-2: specialized_context_count = 0 : i32
// COUNT5-NOT: specialized_context_count = 0 : i32
// COUNT6-COUNT-2: blocker_count = 1 : i32
