// RUN: %vrc-opt --split-input-file --vrc-lower-udonhl-to-udonasm %s | %FileCheck %s

// A memcpy or memmove of the raw heap is one Buffer.BlockCopy within the
// SystemInt32Array: pointers are byte addresses of it, so they are the byte
// offsets of the copy, and BlockCopy copies bytes with memmove semantics at
// any alignment. A size that is not a constant is the count; a zero count
// copies nothing.

// CHECK-NOT: __vrc_raw_memcpy_counter
// CHECK: udonasm.extern "SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32"
// CHECK: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[SOURCE:[^"]+]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[DESTINATION:[^"]+]]"
// CHECK-NEXT: udonasm.push "__0_arg2__param"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[DESTINATION]]"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "[[SOURCE]]"
// CHECK-NEXT: udonasm.push "__0_arg2__param"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// CHECK-NOT: SystemInt32Array.__Get
// CHECK-NOT: SystemInt32Array.__Set
// CHECK: udonasm.jump
module attributes {vrc.external_raw_heap_initialization} {
  "udonhl.global"() <{sym_name = "bytes", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @copy(%to: i32, %from: i32, %size: i32) attributes {vrc.export_id = 1 : i32} {
    %bytes = udonhl.address_of @bytes : !udonhl.ptr<0>
    %destination = "udonhl.ptr_add"(%bytes, %to) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %source = "udonhl.ptr_add"(%bytes, %from) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.memcpy"(%destination, %source, %size) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    "udonhl.memmove"(%source, %destination, %size) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    return
  }
}

// -----

// A constant size is a literal count.

// CHECK-DAG: {initial = "7", name = "[[SEVEN:__vrc_constant_[0-9]+]]", type = "SystemInt32"}
// CHECK-NOT: __vrc_raw_memcpy_counter
// CHECK: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.push "__vrc_raw_heap"
// CHECK-NEXT: udonasm.push "{{[^"]+}}"
// CHECK-NEXT: udonasm.push "[[SEVEN]]"
// CHECK-NEXT: udonasm.extern "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
module attributes {vrc.external_raw_heap_initialization} {
  "udonhl.global"() <{sym_name = "bytes", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func @unaligned() attributes {vrc.export_id = 1 : i32} {
    %bytes = udonhl.address_of @bytes : !udonhl.ptr<0>
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    %destination = "udonhl.ptr_add"(%bytes, %two) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %source = "udonhl.ptr_add"(%bytes, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %seven = arith.constant 7 : i32
    "udonhl.memmove"(%destination, %source, %seven) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    return
  }
}
