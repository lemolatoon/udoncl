// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-plan-static-device-resource-context-specialization --vrc-specialize-static-allocation-contexts --vrc-discover-static-device-resources --vrc-plan-static-device-resource-context-specialization %s > %t
// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-plan-static-device-resource-context-specialization --vrc-specialize-static-allocation-contexts --vrc-discover-static-device-resources --vrc-plan-static-device-resource-context-specialization %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t
// RUN: %FileCheck %s --check-prefix=COUNT2 < %t
// RUN: %FileCheck %s --check-prefix=COUNT3 < %t

// CHECK-DAG: func.func private @allocate.__udoncl_ctx_1
// CHECK-DAG: cloned_function_count = 1 : i32
// CHECK-DAG: rewritten_call_count = 1 : i32
// CHECK-DAG: specialized_context_count = 1 : i32
// CHECK-DAG: context_count = 2 : i32
// CHECK-DAG: allocation_site_count = 2 : i32
// CHECK-DAG: singleton_site_count = 2 : i32
// CHECK-DAG: shared_site_count = 0 : i32
// CHECK-DAG: required_clone_count = 0 : i32
// COUNT1-COUNT-1: call @allocate()
// COUNT1-NOT: call @allocate()
// COUNT2-COUNT-1: call @allocate.__udoncl_ctx_1()
// COUNT2-NOT: call @allocate.__udoncl_ctx_1()
// COUNT3-COUNT-1: call @initialize()
// COUNT3-NOT: call @initialize()

module {
  func.func private @clCreateBuffer() -> i32

  func.func private @allocate() -> i32 {
    %buffer = func.call @clCreateBuffer() : () -> i32
    return %buffer : i32
  }

  func.func private @initialize() {
    %first = func.call @allocate() : () -> i32
    %second = func.call @allocate() : () -> i32
    return
  }

  func.func @Run() attributes {udoncl.export} {
    func.call @initialize() : () -> ()
    return
  }
}
