// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance %s > %t
// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s < %t

// CHECK: call @udonclDeviceBufferView(
// CHECK-SAME: vrc.static_device_operand_provenance
// CHECK-SAME: resource_ids = [1 : i32]
// CHECK: call @udonclDeviceBufferView(
// CHECK-SAME: vrc.static_device_operand_provenance
// CHECK-SAME: resource_ids = [0 : i32]
// CHECK: call @udonclBufferViewResolve(
// CHECK-SAME: vrc.static_device_operand_provenance
// CHECK-SAME: resource_ids = [0 : i32]
// CHECK: call @udonclBufferViewResolve(
// CHECK-SAME: vrc.static_device_operand_provenance
// CHECK-SAME: resource_ids = [1 : i32]
// CHECK: call @clReleaseMemObject(
// CHECK-SAME: vrc.static_device_operand_provenance
// CHECK-SAME: resource_ids = [1 : i32]

module {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, linkage = "internal", storage_type = !llvm.array<40 x i8>, sym_name = "session"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, linkage = "internal", storage_type = !llvm.array<176 x i8>, sym_name = "bindings"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", storage_type = !llvm.array<40 x i8>, sym_name = "persistent_session"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, linkage = "internal", storage_type = !llvm.array<88 x i8>, sym_name = "persistent_binding"}> : () -> ()

  func.func private @clCreateBuffer() -> !udonhl.ptr<0>
  func.func private @clReleaseMemObject(!udonhl.ptr<0>) -> i32
  func.func private @getOpaquePointer() -> !udonhl.ptr<0>
  func.func private @udonclDeviceBufferAdopt(!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
  func.func private @udonclDeviceBufferView(!udonhl.ptr<0>, i32, i32, i32, !udonhl.ptr<0>) -> i32
  func.func private @udonclBufferViewResolve(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32

  func.func private @initializeSession(%fail: i1, %session: !udonhl.ptr<0>, %bindings: !udonhl.ptr<0>) -> i32 {
    %zero = arith.constant 0 : i32
    %error = arith.constant 7 : i32
    %eight = arith.constant 8 : i32
    %bindings_cell = "udonhl.ptr_add"(%session, %eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    cf.cond_br %fail, ^failure, ^success
  ^success:
    "udonhl.store"(%bindings, %bindings_cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    cf.br ^done(%zero : i32)
  ^failure:
    cf.br ^done(%error : i32)
  ^done(%status: i32):
    return %status : i32
  }

  func.func private @viewTensor(%session: !udonhl.ptr<0>, %index: i32, %handle: !udonhl.ptr<0>) {
    %zero = arith.constant 0 : i32
    %eight = arith.constant 8 : i32
    %elements = arith.constant 16 : i32
    %dtype = arith.constant 6 : i32
    %stride = arith.constant 88 : i32
    %bindings_cell = "udonhl.ptr_add"(%session, %eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %bindings_base = "udonhl.load"(%bindings_cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %offset = arith.muli %index, %stride : i32
    %tensor = "udonhl.ptr_add"(%bindings_base, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %viewed = func.call @udonclDeviceBufferView(%handle, %zero, %elements, %dtype, %tensor) : (!udonhl.ptr<0>, i32, i32, i32, !udonhl.ptr<0>) -> i32
    return
  }

  func.func private @selectNullableState(%state: !udonhl.ptr<0>, %condition: i1) -> !udonhl.ptr<0> {
    %zero = arith.constant 0 : i32
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %selected = arith.select %condition, %state, %null : !udonhl.ptr<0>
    return %selected : !udonhl.ptr<0>
  }

  func.func private @mergeNullableState(%state: !udonhl.ptr<0>, %condition: i1) -> !udonhl.ptr<0> {
    %zero = arith.constant 0 : i32
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    cf.cond_br %condition, ^present, ^absent
  ^present:
    cf.br ^done(%state : !udonhl.ptr<0>)
  ^absent:
    cf.br ^done(%null : !udonhl.ptr<0>)
  ^done(%merged: !udonhl.ptr<0>):
    return %merged : !udonhl.ptr<0>
  }

  func.func private @loadUnrelatedOpaquePointer(%state: !udonhl.ptr<0>, %condition: i1) -> !udonhl.ptr<0> {
    %offset = arith.constant 32 : i32
    %cell = "udonhl.ptr_add"(%state, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    cf.cond_br %condition, ^write, ^done
  ^write:
    %opaque = func.call @getOpaquePointer() : () -> !udonhl.ptr<0>
    "udonhl.store"(%opaque, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    cf.br ^done
  ^done:
    %loaded = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    return %loaded : !udonhl.ptr<0>
  }

  func.func private @initializeNullablePointer(%state: !udonhl.ptr<0>, %target: !udonhl.ptr<0>, %condition: i1) -> !udonhl.ptr<0> {
    %offset = arith.constant 8 : i32
    %cell = "udonhl.ptr_add"(%state, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    cf.cond_br %condition, ^write, ^done
  ^write:
    "udonhl.store"(%target, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    cf.br ^done
  ^done:
    %loaded = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    return %loaded : !udonhl.ptr<0>
  }

  func.func @AInitializePersistentPointer(%clear_after_write: i1) attributes {udoncl.export} {
    %true = arith.constant true
    %zero = arith.constant 0 : i32
    %eight = arith.constant 8 : i32
    %twenty = arith.constant 20 : i32
    %elements = arith.constant 16 : i32
    %dtype = arith.constant 6 : i32
    %bytes = arith.constant 64 : i32
    %context = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %resource = func.call @clCreateBuffer() : () -> !udonhl.ptr<0>
    %handle = "udonhl.alloca"(%eight) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %adopted = func.call @udonclDeviceBufferAdopt(%context, %resource, %bytes, %handle) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
    %session = udonhl.address_of @persistent_session : !udonhl.ptr<0>
    %opaque = func.call @loadUnrelatedOpaquePointer(%session, %true) : (!udonhl.ptr<0>, i1) -> !udonhl.ptr<0>
    %binding = udonhl.address_of @persistent_binding : !udonhl.ptr<0>
    %initialized = func.call @initializeNullablePointer(%session, %binding, %true) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i1) -> !udonhl.ptr<0>
    %viewed = func.call @udonclDeviceBufferView(%handle, %zero, %elements, %dtype, %binding) : (!udonhl.ptr<0>, i32, i32, i32, !udonhl.ptr<0>) -> i32
    cf.cond_br %clear_after_write, ^clear, ^done
  ^clear:
    %empty_view = "udonhl.alloca"(%twenty) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    "udonhl.memcpy"(%binding, %empty_view, %twenty) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    %four = arith.constant 4 : i32
    %twelve = arith.constant 12 : i32
    %sixteen = arith.constant 16 : i32
    %field1 = "udonhl.ptr_add"(%binding, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %field2 = "udonhl.ptr_add"(%binding, %eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %field3 = "udonhl.ptr_add"(%binding, %twelve) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %field4 = "udonhl.ptr_add"(%binding, %sixteen) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%zero, %binding) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    "udonhl.store"(%zero, %field1) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    "udonhl.store"(%zero, %field2) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    "udonhl.store"(%zero, %field3) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    "udonhl.store"(%zero, %field4) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    cf.br ^done
  ^done:
    return
  }

  func.func @BUsePersistentPointer() attributes {udoncl.export} {
    %true = arith.constant true
    %zero = arith.constant 0 : i32
    %four = arith.constant 4 : i32
    %eight = arith.constant 8 : i32
    %session = udonhl.address_of @persistent_session : !udonhl.ptr<0>
    %selected_session = func.call @selectNullableState(%session, %true) : (!udonhl.ptr<0>, i1) -> !udonhl.ptr<0>
    %merged_session = func.call @mergeNullableState(%selected_session, %true) : (!udonhl.ptr<0>, i1) -> !udonhl.ptr<0>
    %bindings_cell = "udonhl.ptr_add"(%merged_session, %eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %binding = "udonhl.load"(%bindings_cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %raw_cell = "udonhl.alloca"(%four) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%null, %raw_cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %offset_cell = "udonhl.alloca"(%four) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %length_cell = "udonhl.alloca"(%four) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %resolved = func.call @udonclBufferViewResolve(%binding, %raw_cell, %offset_cell, %length_cell) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }

  func.func @Run(%condition: i1) attributes {udoncl.export} {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %four = arith.constant 4 : i32
    %eight = arith.constant 8 : i32
    %eighty_eight = arith.constant 88 : i32
    %elements = arith.constant 16 : i32
    %dtype = arith.constant 6 : i32
    %bytes = arith.constant 64 : i32
    %context = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %resource = func.call @clCreateBuffer() : () -> !udonhl.ptr<0>
    %handle = "udonhl.alloca"(%eight) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %adopted = func.call @udonclDeviceBufferAdopt(%context, %resource, %bytes, %handle) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32

    %session = udonhl.address_of @session : !udonhl.ptr<0>
    %bindings = udonhl.address_of @bindings : !udonhl.ptr<0>
    %status = func.call @initializeSession(%condition, %session, %bindings) : (i1, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %initialized = arith.cmpi eq, %status, %zero : i32
    cf.cond_br %initialized, ^use, ^failure

  ^use:
    func.call @viewTensor(%session, %one, %handle) : (!udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> ()

    %tensor = "udonhl.ptr_add"(%bindings, %eighty_eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %raw_cell = "udonhl.alloca"(%four) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%null, %raw_cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %offset_cell = "udonhl.alloca"(%four) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %length_cell = "udonhl.alloca"(%four) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %resolved = func.call @udonclBufferViewResolve(%tensor, %raw_cell, %offset_cell, %length_cell) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %raw = "udonhl.load"(%raw_cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %released = func.call @clReleaseMemObject(%raw) : (!udonhl.ptr<0>) -> i32
    return
  ^failure:
    return
  }
}
