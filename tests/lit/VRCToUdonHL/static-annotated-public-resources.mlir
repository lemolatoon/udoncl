// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-plan-static-device-resource-context-specialization --vrc-specialize-static-allocation-contexts --vrc-discover-static-device-resources --vrc-infer-static-device-resource-requirements --vrc-propagate-device-resource-provenance --vrc-classify-annotated-public-device-resources --vrc-classify-static-public-device-resources --vrc-analyze-static-device-resource-persistence --vrc-build-static-device-resource-inventory %s > %t
// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-plan-static-device-resource-context-specialization --vrc-specialize-static-allocation-contexts --vrc-discover-static-device-resources --vrc-infer-static-device-resource-requirements --vrc-propagate-device-resource-provenance --vrc-classify-annotated-public-device-resources --vrc-classify-static-public-device-resources --vrc-analyze-static-device-resource-persistence --vrc-build-static-device-resource-inventory %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s < %t

// CHECK: vrc.static_declared_public_resources = {resource_ids = array<i32: 0, 1, 2, 3>
// CHECK-SAME: vrc.static_device_resource_inventory =
// CHECK-SAME: public = true, {{[^}]*}}resource_id = 0 : i32
// CHECK-SAME: public = true, {{[^}]*}}resource_id = 1 : i32
// CHECK-SAME: public = true, {{[^}]*}}resource_id = 2 : i32
// CHECK-SAME: public = true, {{[^}]*}}resource_id = 3 : i32
// CHECK-SAME: public = false, resource_id = 4 : i32
// CHECK-SAME: vrc.static_device_resource_public_bindings = {resources = [
// CHECK-SAME: {capacity_bytes = 128 : i64, data_type = "float32", logical_bytes = 128 : i64, name = "x", public_access = "input", public_index = 0 : i32, resource_id = 0 : i32, resource_kind = "allocation"}
// CHECK-SAME: {capacity_bytes = 128 : i64, data_type = "float32", logical_bytes = 128 : i64, name = "y", public_access = "input", public_index = 1 : i32, resource_id = 1 : i32, resource_kind = "allocation"}
// CHECK-SAME: {capacity_bytes = 128 : i64, data_type = "int32", logical_bytes = 128 : i64, name = "result", public_access = "output", public_index = 0 : i32, resource_id = 2 : i32, resource_kind = "allocation"}
// CHECK-SAME: {capacity_bytes = 128 : i64, data_type = "float32", logical_bytes = 128 : i64, name = "state", public_access = "inout", public_index = 0 : i32, resource_id = 3 : i32, resource_kind = "allocation"}
// CHECK-SAME: ], schema_version = 1 : i32}

module {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "x"}> {udoncl.public = "float32"} : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "result"}> {udoncl.public = "int32"} : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "y"}> {udoncl.public = "float32"} : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "state"}> {udoncl.public = "float32"} : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "scratch"}> : () -> ()
  func.func private @clCreateBuffer(!udonhl.ptr<0>, i64, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> !udonhl.ptr<0>
  func.func private @clReleaseMemObject(!udonhl.ptr<0>) -> i32

  // A helper called once per buffer: each call is its own allocation
  // context once contexts are specialized.
  func.func @create(%context: !udonhl.ptr<0>, %flags: i64, %bytes: i32) -> !udonhl.ptr<0> {
    %zero = arith.constant 0 : i32
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %buffer = func.call @clCreateBuffer(%context, %flags, %bytes, %null, %null) : (!udonhl.ptr<0>, i64, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> !udonhl.ptr<0>
    return %buffer : !udonhl.ptr<0>
  }

  func.func @Initialize(%context: !udonhl.ptr<0>) attributes {udoncl.export} {
    %read_only = arith.constant 4 : i64
    %write_only = arith.constant 2 : i64
    %read_write = arith.constant 1 : i64
    %bytes = arith.constant 128 : i32
    %scratch_bytes = arith.constant 64 : i32
    %x = func.call @create(%context, %read_only, %bytes) : (!udonhl.ptr<0>, i64, i32) -> !udonhl.ptr<0>
    %x_address = udonhl.address_of @x : !udonhl.ptr<0>
    "udonhl.store"(%x, %x_address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %y = func.call @create(%context, %read_only, %bytes) : (!udonhl.ptr<0>, i64, i32) -> !udonhl.ptr<0>
    %y_address = udonhl.address_of @y : !udonhl.ptr<0>
    "udonhl.store"(%y, %y_address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %result = func.call @create(%context, %write_only, %bytes) : (!udonhl.ptr<0>, i64, i32) -> !udonhl.ptr<0>
    %result_address = udonhl.address_of @result : !udonhl.ptr<0>
    "udonhl.store"(%result, %result_address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    // A CL_MEM_READ_WRITE public buffer is one U# both writes and reads.
    %state = func.call @create(%context, %read_write, %bytes) : (!udonhl.ptr<0>, i64, i32) -> !udonhl.ptr<0>
    %state_address = udonhl.address_of @state : !udonhl.ptr<0>
    "udonhl.store"(%state, %state_address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    // A private buffer stays private, whatever its flags.
    %scratch = func.call @create(%context, %read_write, %scratch_bytes) : (!udonhl.ptr<0>, i64, i32) -> !udonhl.ptr<0>
    %scratch_address = udonhl.address_of @scratch : !udonhl.ptr<0>
    "udonhl.store"(%scratch, %scratch_address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }

  // Disposing a buffer leaves the variable null, which it may be.
  func.func @Dispose() attributes {udoncl.export} {
    %address = udonhl.address_of @x : !udonhl.ptr<0>
    %buffer = "udonhl.load"(%address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %status = func.call @clReleaseMemObject(%buffer) : (!udonhl.ptr<0>) -> i32
    %zero = arith.constant 0 : i32
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%null, %address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }
}
