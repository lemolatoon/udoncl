// RUN: %vrc-opt --split-input-file --vrc-place-host-objects %s | %FileCheck %s

// The i16 fields of a split object are a part in the UInt16 heap, and an
// array of shorts is one UInt16 part of one field (stride 2). An i16 value is
// sign-agnostic: the load gives the 16 bits zero-extended, as a raw i16 load
// does, and the extensions after it stay as they are: the unsigned one an
// arith.extui, the signed one (legalized before placement, since the Udon
// lowering has no i16 sign extension) an arith.extui, xor 0x8000 and
// subtraction of 0x8000. The initial image holds the 16 bits of each element
// (-2 is 0xFFFE).

// CHECK-LABEL: module attributes {vrc.typed_heaps = {objects = [{bytes = 16 : i64, kind = "global", logical_base = 2 : i64, name = "h", parts = [{base = 0 : i64, fields = [0], heap = "UInt16", length = 8 : i64}], stride = 2 : i64}], uint16 = {initial_value = array<i16: 1, -2, -32768, 0, 0, 0, 0, 0>, length = 8 : i64}}}
// CHECK-NOT: vrc.byte_heap
// CHECK-NOT: udonhl.global
// CHECK-LABEL: func.func @get
// CHECK: %[[SLOT:.+]] = arith.andi %arg0
// CHECK: %[[VALUE:.+]] = udonhl.typed_heap_load "UInt16"[%[[SLOT]]] : i16
// CHECK: %[[LOW:.+]] = arith.extui %[[VALUE]] : i16 to i32
// CHECK: %[[FLIPPED:.+]] = arith.xori %[[LOW]], %c32768_i32
// CHECK: arith.subi %[[FLIPPED]], %c32768_i32
// CHECK-NOT: "udonhl.load"
// CHECK-LABEL: func.func @put
// CHECK: %[[NARROW:.+]] = arith.trunci %arg1 : i32 to i16
// CHECK: udonhl.typed_heap_store %[[NARROW]], "UInt16"[%{{.+}}] : i16
// CHECK-NOT: "udonhl.store"
module {
  "udonhl.global"() <{sym_name = "h", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 0, -2, -1, 0, -128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 2 : i64}> : () -> ()

  func.func @get(%index: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    %seven = arith.constant 7 : i32
    %two = arith.constant 2 : i32
    %h = udonhl.address_of @h : !udonhl.ptr<0>
    %slot = arith.andi %index, %seven : i32
    %offset = arith.muli %slot, %two : i32
    %element = "udonhl.ptr_add"(%h, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %value = "udonhl.load"(%element) <{alignment = 2 : i64}> : (!udonhl.ptr<0>) -> i16
    %sign = arith.constant 32768 : i32
    %unsigned = arith.extui %value : i16 to i32
    %flipped = arith.xori %unsigned, %sign : i32
    %signed = arith.subi %flipped, %sign : i32
    %sum = arith.addi %signed, %unsigned : i32
    return %sum : i32
  }

  func.func @put(%index: i32, %value: i32) attributes {vrc.export_id = 2 : i32} {
    %seven = arith.constant 7 : i32
    %two = arith.constant 2 : i32
    %h = udonhl.address_of @h : !udonhl.ptr<0>
    %slot = arith.andi %index, %seven : i32
    %offset = arith.muli %slot, %two : i32
    %element = "udonhl.ptr_add"(%h, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %narrow = arith.trunci %value : i32 to i16
    "udonhl.store"(%narrow, %element) <{alignment = 2 : i64}> : (i16, !udonhl.ptr<0>) -> ()
    return
  }
}

// -----

// `struct { int a; short h; char c; float f; } r[4]` (sizeof 12, h at 4, c
// at 6, f at 8) is split into four parts of one field each: Int32 [a],
// Single [f], Byte [c] and UInt16 [h]. `r[i].h` is UInt16 element i,
// `r[2].h` element 2. A copy of whole records is one copy per part, the
// UInt16 part's an Array.Copy like the Int32 and Single parts', and a zero
// memset one clear per part.

// CHECK-LABEL: module attributes {
// CHECK-SAME: vrc.byte_heap = {bytes = 5 : i64, initial_value = array<i8: 0, 120, 0, 0, 0>, objects = []}
// CHECK-SAME: vrc.typed_heaps = {int32 = {initial_value = array<i32: 7, 0, 0, 0>, length = 4 : i64}, objects = [{bytes = 48 : i64, kind = "global", logical_base = 12 : i64, name = "r", parts = [{base = 0 : i64, fields = [0], heap = "Int32", length = 4 : i64}, {base = 0 : i64, fields = [8], heap = "Single", length = 4 : i64}, {base = 1 : i64, fields = [6], heap = "Byte", length = 4 : i64}, {base = 0 : i64, fields = [4], heap = "UInt16", length = 4 : i64}], stride = 12 : i64}], single = {initial_value = array<i32: 1069547520, 0, 0, 0>, length = 4 : i64}, uint16 = {initial_value = array<i16: -3, 0, 0, 0>, length = 4 : i64}}
// CHECK-LABEL: func.func @put
// CHECK: %[[RECORD:.+]] = arith.andi %arg0
// CHECK: udonhl.typed_heap_store %arg1, "Int32"[%[[RECORD]]] : i32
// CHECK: udonhl.typed_heap_store %arg2, "UInt16"[%[[RECORD]]] : i16
// CHECK: %[[C:.+]] = arith.addi %[[RECORD]], %c1_i32
// CHECK: %[[C_ADDRESS:.+]] = "udonhl.inttoptr"(%[[C]])
// CHECK: udonhl.byte_heap_store %arg3, %[[C_ADDRESS]] : i8, !udonhl.ptr<0>
// CHECK: udonhl.typed_heap_store %arg4, "Single"[%[[RECORD]]] : f32
// CHECK-NOT: "udonhl.store"
// CHECK-LABEL: func.func @get
// CHECK: %[[TWO:.+]] = arith.constant 2 : i32
// CHECK: %[[H:.+]] = udonhl.typed_heap_load "UInt16"[%[[TWO]]] : i16
// CHECK: arith.extui %[[H]] : i16 to i32
// CHECK-NOT: "udonhl.load"
// CHECK-LABEL: func.func @copy
// CHECK-DAG: %[[ZERO:.+]] = arith.constant 0 : i32
// CHECK-DAG: %[[ONE:.+]] = arith.constant 1 : i32
// CHECK: udonhl.typed_heap_copy "Int32"[%[[ONE]]], [%[[ZERO]]], %[[ONE]]
// CHECK: udonhl.typed_heap_copy "Single"[%[[ONE]]], [%[[ZERO]]], %[[ONE]]
// CHECK: udonhl.byte_heap_copy
// CHECK: udonhl.typed_heap_copy "UInt16"[%[[ONE]]], [%[[ZERO]]], %[[ONE]]
// CHECK: udonhl.typed_heap_clear "UInt16"[%[[ZERO]]], %c4_i32
// CHECK-NOT: "udonhl.memcpy"
// CHECK-NOT: "udonhl.memset"
module {
  "udonhl.global"() <{sym_name = "r", storage_type = !llvm.array<48 x i8>, initial_value = array<i8: 7, 0, 0, 0, -3, -1, 120, 0, 0, 0, -64, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

  func.func @put(%index: i32, %a: i32, %h: i16, %c: i8, %f: f32) attributes {vrc.export_id = 1 : i32} {
    %three = arith.constant 3 : i32
    %twelve = arith.constant 12 : i32
    %four = arith.constant 4 : i32
    %six = arith.constant 6 : i32
    %eight = arith.constant 8 : i32
    %r = udonhl.address_of @r : !udonhl.ptr<0>
    %record = arith.andi %index, %three : i32
    %offset = arith.muli %record, %twelve : i32
    %element = "udonhl.ptr_add"(%r, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%a, %element) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %h_address = "udonhl.ptr_add"(%element, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%h, %h_address) <{alignment = 4 : i64}> : (i16, !udonhl.ptr<0>) -> ()
    %c_address = "udonhl.ptr_add"(%element, %six) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%c, %c_address) <{alignment = 2 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    %f_address = "udonhl.ptr_add"(%element, %eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%f, %f_address) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    return
  }

  func.func @get() -> i32 attributes {vrc.export_id = 2 : i32} {
    %twenty_eight = arith.constant 28 : i32
    %r = udonhl.address_of @r : !udonhl.ptr<0>
    %h_address = "udonhl.ptr_add"(%r, %twenty_eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %h = "udonhl.load"(%h_address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i16
    %wide = arith.extui %h : i16 to i32
    return %wide : i32
  }

  // r[1] = r[0]; memset(r, 0, sizeof r).
  func.func @copy() attributes {vrc.export_id = 3 : i32} {
    %twelve = arith.constant 12 : i32
    %bytes = arith.constant 48 : i32
    %zero = arith.constant 0 : i8
    %r = udonhl.address_of @r : !udonhl.ptr<0>
    %second = "udonhl.ptr_add"(%r, %twelve) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.memcpy"(%second, %r, %twelve) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    "udonhl.memset"(%r, %zero, %bytes) : (!udonhl.ptr<0>, i8, i32) -> ()
    return
  }
}

// -----

// An i1 load or store (a `_Bool` global LLVM shrank to i1) is a byte with the
// value 0 or 1, as in the raw heap: an object of i1 accesses is a Byte heap
// object, and an i1 field a field of the Byte part.

// CHECK-LABEL: module attributes {vrc.byte_heap = {bytes = 6 : i64, initial_value = array<i8: 0, 1>, objects = [{base = 1 : i64, bytes = 1 : i64, kind = "global", name = "ready"}]}
// CHECK-SAME: vrc.typed_heaps = {int32 = {initial_value = array<i32>, length = 4 : i64}, objects = [{bytes = 32 : i64, kind = "global", logical_base = 8 : i64, name = "entries", parts = [{base = 0 : i64, fields = [0], heap = "Int32", length = 4 : i64}, {base = 2 : i64, fields = [4], heap = "Byte", length = 4 : i64}], stride = 8 : i64}]}}
// CHECK-LABEL: func.func @toggle
// CHECK: %[[READY:.+]] = "udonhl.inttoptr"(%c1_i32)
// CHECK: %[[OLD:.+]] = udonhl.byte_heap_load %[[READY]] : !udonhl.ptr<0> -> i1
// CHECK: udonhl.byte_heap_store %{{.+}}, %[[READY]] : i1, !udonhl.ptr<0>
// CHECK: udonhl.typed_heap_store %arg1, "Int32"[%[[RECORD:.+]]] : i32
// CHECK: %[[FLAG:.+]] = arith.addi %[[RECORD]], %c2_i32
// CHECK: %[[FLAG_ADDRESS:.+]] = "udonhl.inttoptr"(%[[FLAG]])
// CHECK: udonhl.byte_heap_store %[[OLD]], %[[FLAG_ADDRESS]] : i1, !udonhl.ptr<0>
// CHECK-NOT: "udonhl.store"
// CHECK-NOT: "udonhl.load"
module {
  "udonhl.global"() <{sym_name = "ready", storage_type = i1, initial_value = true, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "entries", storage_type = !llvm.array<32 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

  func.func @toggle(%index: i32, %value: i32) attributes {vrc.export_id = 1 : i32} {
    %true = arith.constant true
    %three = arith.constant 3 : i32
    %four = arith.constant 4 : i32
    %eight = arith.constant 8 : i32
    %ready = udonhl.address_of @ready : !udonhl.ptr<0>
    %old = "udonhl.load"(%ready) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i1
    %new = arith.xori %old, %true : i1
    "udonhl.store"(%new, %ready) <{alignment = 1 : i64}> : (i1, !udonhl.ptr<0>) -> ()
    %entries = udonhl.address_of @entries : !udonhl.ptr<0>
    %record = arith.andi %index, %three : i32
    %offset = arith.muli %record, %eight : i32
    %entry = "udonhl.ptr_add"(%entries, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%value, %entry) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %flag = "udonhl.ptr_add"(%entry, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%old, %flag) <{alignment = 4 : i64}> : (i1, !udonhl.ptr<0>) -> ()
    return
  }
}
