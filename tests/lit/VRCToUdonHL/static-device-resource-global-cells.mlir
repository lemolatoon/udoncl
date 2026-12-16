// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance %s > %t
// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance --vrc-propagate-device-resource-provenance %s > %t.rerun
// RUN: diff %t %t.rerun
// RUN: %FileCheck %s < %t

// CHECK: vrc.static_device_global_cell_provenance = {cells = [
// CHECK-SAME: {global = @forwarded, may_be_null = true, resource_ids = [0 : i32, 1 : i32], unknown = false}
// CHECK-SAME: {global = @primary, may_be_null = true, resource_ids = [0 : i32, 1 : i32], unknown = false}
// CHECK-SAME: {global = @single, may_be_null = true, resource_ids = [2 : i32], unknown = false}
// CHECK-SAME: ], schema_version = 1 : i32}
// CHECK: call @clReleaseMemObject(
// CHECK-SAME: vrc.static_device_operand_provenance
// CHECK-SAME: may_be_null = true
// CHECK-SAME: resource_ids = [0 : i32, 1 : i32]
// CHECK: call @consumeOrdinaryObject(
// CHECK-NOT: vrc.static_device_operand_provenance
// CHECK: return

module {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "primary"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "forwarded"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "ordinary_pointer"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "single"}> : () -> ()
  func.func private @clCreateBuffer() -> !udonhl.ptr<0>
  func.func private @clReleaseMemObject(!udonhl.ptr<0>) -> i32
  func.func private @createOrdinaryObject() -> !udonhl.ptr<0>
  func.func private @consumeOrdinaryObject(!udonhl.ptr<0>)

  func.func @AInitialize() attributes {udoncl.export} {
    %resource = func.call @clCreateBuffer() : () -> !udonhl.ptr<0>
    %address = udonhl.address_of @primary : !udonhl.ptr<0>
    "udonhl.store"(%resource, %address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }

  func.func @BInitializeAgain() attributes {udoncl.export} {
    %resource = func.call @clCreateBuffer() : () -> !udonhl.ptr<0>
    %address = udonhl.address_of @primary : !udonhl.ptr<0>
    "udonhl.store"(%resource, %address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }

  func.func @CForward() attributes {udoncl.export} {
    %source = udonhl.address_of @primary : !udonhl.ptr<0>
    %resource = "udonhl.load"(%source) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %destination = udonhl.address_of @forwarded : !udonhl.ptr<0>
    "udonhl.store"(%resource, %destination) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }

  func.func @DRun() attributes {udoncl.export} {
    %address = udonhl.address_of @forwarded : !udonhl.ptr<0>
    %resource = "udonhl.load"(%address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %status = func.call @clReleaseMemObject(%resource) : (!udonhl.ptr<0>) -> i32
    return
  }

  func.func @EOrdinaryPointer() attributes {udoncl.export} {
    %object = func.call @createOrdinaryObject() : () -> !udonhl.ptr<0>
    %address = udonhl.address_of @ordinary_pointer : !udonhl.ptr<0>
    "udonhl.store"(%object, %address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %loaded = "udonhl.load"(%address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    func.call @consumeOrdinaryObject(%loaded) : (!udonhl.ptr<0>) -> ()
    return
  }

  func.func @FSingle() attributes {udoncl.export} {
    %resource = func.call @clCreateBuffer() : () -> !udonhl.ptr<0>
    %address = udonhl.address_of @single : !udonhl.ptr<0>
    "udonhl.store"(%resource, %address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }

  func.func @ZDispose() attributes {udoncl.export} {
    %zero = arith.constant 0 : i32
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %primary_address = udonhl.address_of @primary : !udonhl.ptr<0>
    %forwarded_address = udonhl.address_of @forwarded : !udonhl.ptr<0>
    "udonhl.store"(%null, %primary_address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    "udonhl.store"(%null, %forwarded_address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }
}
