// RUN: %vrc-opt --vrc-discover-static-device-resources %s > %t
// RUN: %vrc-opt --vrc-discover-static-device-resources %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t
// RUN: %FileCheck %s --check-prefix=COUNT2 < %t
// RUN: %FileCheck %s --check-prefix=COUNT3 < %t
// RUN: %FileCheck %s --check-prefix=COUNT4 < %t
// RUN: %FileCheck %s --check-prefix=COUNT5 < %t
// RUN: %FileCheck %s --check-prefix=COUNT6 < %t
// RUN: %FileCheck %s --check-prefix=COUNT7 < %t
// RUN: %FileCheck %s --check-prefix=COUNT8 < %t

// CHECK-DAG: callee = @allocate, caller = @RunRepeat, occurrence = 0 : i32
// CHECK-DAG: callee = @allocate, caller = @RunRepeat, occurrence = 1 : i32
// CHECK-DAG: function = @RunDirect, occurrence = 0 : i32, primitive = "clCreateBuffer"
// CHECK-DAG: function = @RunDirect, occurrence = 0 : i32, primitive = "udonclCreateBufferForQueue"
// CHECK-DAG: callee = @nested_allocate, caller = @RunNested, occurrence = 0 : i32
// CHECK-DAG: callee = @allocate, caller = @nested_allocate, occurrence = 0 : i32
// CHECK-DAG: schema_version = 1 : i32
// COUNT1-COUNT-8: context_id =
// COUNT1-NOT: context_id =
// COUNT2-COUNT-2: root = @RunBranch
// COUNT2-NOT: root = @RunBranch
// COUNT3-COUNT-2: root = @RunDirect
// COUNT3-NOT: root = @RunDirect
// COUNT4-COUNT-1: root = @RunNested
// COUNT4-NOT: root = @RunNested
// COUNT5-COUNT-1: root = @RunOther
// COUNT5-NOT: root = @RunOther
// COUNT6-COUNT-2: root = @RunRepeat
// COUNT6-NOT: root = @RunRepeat
// COUNT7-COUNT-3: vrc.static_device_allocation_site
// COUNT7-NOT: vrc.static_device_allocation_site
// COUNT8-COUNT-8: vrc.static_device_call_site
// COUNT8-NOT: vrc.static_device_call_site

module {
  func.func private @clCreateBuffer() -> i32
  func.func private @udonclCreateBufferForQueue() -> i32
  func.func private @external_log()

  func.func @allocate() -> i32 {
    %buffer = func.call @clCreateBuffer() : () -> i32
    return %buffer : i32
  }

  func.func @non_resource_helper() {
    func.call @external_log() : () -> ()
    return
  }

  func.func @nested_allocate() -> i32 {
    %buffer = func.call @allocate() : () -> i32
    return %buffer : i32
  }

  func.func @unreachable_indirect() {
    %callee = func.constant @external_log : () -> ()
    func.call_indirect %callee() : () -> ()
    return
  }

  func.func @RunRepeat() attributes {vrc.export_id = 4 : i32} {
    %first = func.call @allocate() : () -> i32
    %second = func.call @allocate() : () -> i32
    return
  }

  func.func @RunDirect() attributes {vrc.export_id = 2 : i32} {
    %first = func.call @clCreateBuffer() : () -> i32
    func.call @non_resource_helper() : () -> ()
    %second = func.call @udonclCreateBufferForQueue() : () -> i32
    return
  }

  func.func @RunBranch(%condition: i1) attributes {vrc.export_id = 1 : i32} {
    cf.cond_br %condition, ^left, ^right
  ^left:
    %left_buffer = func.call @allocate() : () -> i32
    cf.br ^exit
  ^right:
    %right_buffer = func.call @allocate() : () -> i32
    cf.br ^exit
  ^exit:
    return
  }

  func.func @RunOther() attributes {vrc.export_id = 3 : i32} {
    %buffer = func.call @allocate() : () -> i32
    return
  }

  func.func @RunNested() attributes {udoncl.export, vrc.export_id = 5 : i32} {
    %buffer = func.call @nested_allocate() : () -> i32
    return
  }
}
