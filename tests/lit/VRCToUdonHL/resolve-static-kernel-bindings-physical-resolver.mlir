// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-resolve-static-kernel-bindings %s | %FileCheck %s

// The same SSA value may be both input and output of one resolver. Only the
// output operand is a writer, and the successful path dominates both draws.
// CHECK-LABEL: func.func @one_writer
// CHECK-COUNT-2: vrc.static_kernel_binding_snapshot = {kernel_id = 8 : i32, resources = [{access = "write", kind = "allocation", operand_index = 0 : i32, resource_id = 2 : i32}]
module attributes {vrc.static_device_resource_provenance = {schema_version = 1 : i32}} {
  func.func private @udonclResolvePhysicalBuffer(!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @one_writer(%slot: !udonhl.ptr<0>) {
    %zero = arith.constant 0 : i32
    %status = call @udonclResolvePhysicalBuffer(%slot, %slot) {vrc.static_device_operand_provenance = [{index = 0 : i32, cases = [{may_be_null = false, unknown = false, resource_ids = [2 : i32]}]}]} : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %ok = arith.cmpi eq, %status, %zero : i32
    cf.cond_br %ok, ^draw, ^failed
  ^draw:
    %token = "udonhl.load"(%slot) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %buffer = builtin.unrealized_conversion_cast %token : i32 to !vrc.buffer
    %desc = vrc.dispatch_desc_create {kernel_id = 8 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    %first = vrc.dispatch %desc(%buffer) {argument_kinds = ["buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 8 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["write"]} : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    cf.br ^next
  ^next:
    %second = vrc.dispatch %desc(%buffer) {argument_kinds = ["buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 8 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["write"]} : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    return
  ^failed:
    return
  }
}

// -----

module attributes {vrc.static_device_resource_provenance = {schema_version = 1 : i32}} {
  func.func private @udonclResolvePhysicalBuffer(!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @two_writers(%handle: !udonhl.ptr<0>, %slot: !udonhl.ptr<0>) {
    %one = call @udonclResolvePhysicalBuffer(%handle, %slot) : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %two = call @udonclResolvePhysicalBuffer(%handle, %slot) : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %token = "udonhl.load"(%slot) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %buffer = builtin.unrealized_conversion_cast %token : i32 to !vrc.buffer
    %desc = vrc.dispatch_desc_create {kernel_id = 8 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    // expected-error @below {{static dispatch physical output cell must have one resolve writer}}
    %draw = vrc.dispatch %desc(%buffer) {argument_kinds = ["buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 8 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["write"]} : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    return
  }
}

// -----

module attributes {vrc.static_device_resource_provenance = {schema_version = 1 : i32}} {
  func.func private @udonclResolvePhysicalBuffer(!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @unchecked_writer(%handle: !udonhl.ptr<0>, %slot: !udonhl.ptr<0>) {
    %unchecked = call @udonclResolvePhysicalBuffer(%handle, %slot) : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %token = "udonhl.load"(%slot) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %buffer = builtin.unrealized_conversion_cast %token : i32 to !vrc.buffer
    %desc = vrc.dispatch_desc_create {kernel_id = 8 : i32, scalar_kinds = []} : () -> !vrc.dispatch_desc
    // expected-error @below {{static dispatch requires a dominating successful buffer resolve}}
    %draw = vrc.dispatch %desc(%buffer) {argument_kinds = ["buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 8 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["write"]} : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    return
  }
}
