// RUN: %vrc-opt --vrc-lower-host-to-native --verify-each %s | %FileCheck %s

module {
  "udonhl.global"() <{alignment = 8 : i64, initial_value = array<i8: 0, 0, 0, 0, 13, 0, 0, 0>, linkage = "internal", storage_type = !llvm.array<8 x i8>, sym_name = "data"}> : () -> ()
  "udonhl.global"() <{alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", relocations = [{addend = 4 : i32, offset = 0 : i32, symbol = @data}], storage_type = !udonhl.ptr<0>, sym_name = "record"}> : () -> ()

  func.func @entry(%delta: i32) -> i32 {
    %record = udonhl.address_of @record : !udonhl.ptr<0>
    %pointer = "udonhl.load"(%record) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %value = "udonhl.load"(%pointer) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %size = arith.constant 4 : i32
    %cell = "udonhl.alloca"(%size) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %result = arith.addi %value, %delta : i32
    "udonhl.store"(%result, %cell) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %copy = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    return %copy : i32
  }
}

// CHECK-LABEL: func.func @entry
// CHECK: %[[RECORD:.*]] = arith.constant 16 : i32
// CHECK: call @__vrc_native_host_load(%[[RECORD]], {{.*}}) : (i32, i32, i32) -> i64
// CHECK: call @__vrc_native_host_alloca
// CHECK: call @__vrc_native_host_store
// CHECK: call @__vrc_native_host_release
// CHECK: return
// CHECK: llvm.mlir.global internal constant @__vrc_native_host_image
// CHECK-LABEL: func.func @__vrc_native_host_initialize
// CHECK: call @__vrc_native_host_reset
// CHECK-NOT: udonhl.
