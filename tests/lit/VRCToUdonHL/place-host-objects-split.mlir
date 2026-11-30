// RUN: %vrc-opt --split-input-file --vrc-place-host-objects %s | %FileCheck %s

// An object whose loads and stores are not all i8 is split into partial
// structs: its record stride is the smallest period of its accesses at
// which every offset class is one field of one type and width, and each
// field primitive type is one part, an array of structures in its heap
// (i32 and pointers in the Int32 heap, f32 in the Single heap, i8 in the
// Byte heap). `struct { int a; float b; int c; char tag; } s[4]` is the
// Int32 part [a0, c0, a1, c1, ...], the Single part [b0, b1, ...] and the
// Byte part [tag0, tag1, ...]. An access is resolved at compile time to its
// part element: `s[i].c` is Int32 element `2*i + 1`, `s[2].c` element 5,
// `s[i].tag` Byte element `1 + i` (after the reserved element 0). A pointer
// into the object is a logical byte address (16 here), never an element
// index. The initial image of each heap is a prefix of it.

// CHECK-LABEL: module attributes {
// CHECK-SAME: vrc.byte_heap = {bytes = 5 : i64, initial_value = array<i8: 0, 0, 0, 9, 0>, objects = []}
// CHECK-SAME: vrc.typed_heaps = {int32 = {initial_value = array<i32: 0, 0, 7, 0, 0, 0, 0, 0>, length = 8 : i64}, objects = [{bytes = 64 : i64, kind = "global", logical_base = 16 : i64, name = "s", parts = [{base = 0 : i64, fields = [0, 8], heap = "Int32", length = 8 : i64}, {base = 0 : i64, fields = [4], heap = "Single", length = 4 : i64}, {base = 1 : i64, fields = [12], heap = "Byte", length = 4 : i64}], stride = 16 : i64}], single = {initial_value = array<i32: 0, 1069547520, 0, 0>, length = 4 : i64}}
// CHECK-NOT: udonhl.global
// CHECK-LABEL: func.func @put
// CHECK: %[[RECORD:.+]] = arith.andi %arg0
// CHECK-NOT: arith.muli %[[RECORD]], %c16
// CHECK: %[[A:.+]] = arith.muli %[[RECORD]], %c2_i32
// CHECK: udonhl.typed_heap_store %arg1, "Int32"[%[[A]]] : i32
// CHECK: udonhl.typed_heap_store %arg3, "Single"[%[[RECORD]]] : f32
// CHECK: %[[C:.+]] = arith.addi %[[A]], %c1_i32
// CHECK: udonhl.typed_heap_store %arg2, "Int32"[%[[C]]] : i32
// CHECK: %[[TAG:.+]] = arith.addi %[[RECORD]], %c1_i32
// CHECK: %[[TAG_ADDRESS:.+]] = "udonhl.inttoptr"(%[[TAG]])
// CHECK: udonhl.byte_heap_store %arg4, %[[TAG_ADDRESS]] : i8, !udonhl.ptr<0>
// CHECK-NOT: "udonhl.store"
// CHECK-LABEL: func.func @get
// CHECK: %[[FIVE:.+]] = arith.constant 5 : i32
// CHECK: udonhl.typed_heap_load "Int32"[%[[FIVE]]] : i32
// CHECK: udonhl.typed_heap_load "Single"[%{{.+}}] : f32
// CHECK-NOT: "udonhl.load"
module {
  "udonhl.global"() <{sym_name = "s", storage_type = !llvm.array<64 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, -64, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

  func.func @put(%index: i32, %a: i32, %c: i32, %b: f32, %tag: i8) attributes {vrc.export_id = 1 : i32} {
    %three = arith.constant 3 : i32
    %sixteen = arith.constant 16 : i32
    %four = arith.constant 4 : i32
    %eight = arith.constant 8 : i32
    %twelve = arith.constant 12 : i32
    %s = udonhl.address_of @s : !udonhl.ptr<0>
    %record = arith.andi %index, %three : i32
    %offset = arith.muli %record, %sixteen : i32
    %element = "udonhl.ptr_add"(%s, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%a, %element) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %b_address = "udonhl.ptr_add"(%element, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%b, %b_address) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    %c_address = "udonhl.ptr_add"(%element, %eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%c, %c_address) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %tag_address = "udonhl.ptr_add"(%element, %twelve) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%tag, %tag_address) <{alignment = 4 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    return
  }

  func.func @get(%index: i32) -> f32 attributes {vrc.export_id = 2 : i32} {
    %three = arith.constant 3 : i32
    %sixteen = arith.constant 16 : i32
    %four = arith.constant 4 : i32
    %forty = arith.constant 40 : i32
    %s = udonhl.address_of @s : !udonhl.ptr<0>
    %c_address = "udonhl.ptr_add"(%s, %forty) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %c = "udonhl.load"(%c_address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %record = arith.andi %index, %three : i32
    %offset = arith.muli %record, %sixteen : i32
    %element = "udonhl.ptr_add"(%s, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %b_address = "udonhl.ptr_add"(%element, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %b = "udonhl.load"(%b_address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> f32
    %wide = arith.sitofp %c : i32 to f32
    %sum = arith.addf %b, %wide : f32
    return %sum : f32
  }
}

// -----

// A float array is one Single part with one field: its stride is the width
// of a float. An address the IR only gives as a pointer (here one advanced
// in a loop) is divided by the stride: the access is exact, since the
// analysis proves the pointer is the start of a float of the array, and the
// element index is (p >> 2) - 1 for the logical base 4. The comparisons of
// two addresses of the array, and with null, stay as they are and compare
// logical addresses, which keep the C order and distance.

// CHECK-LABEL: module attributes {vrc.typed_heaps = {objects = [{bytes = 16 : i64, kind = "global", logical_base = 4 : i64, name = "w", parts = [{base = 0 : i64, fields = [0], heap = "Single", length = 4 : i64}], stride = 4 : i64}], single = {initial_value = array<i32: 1065353216, 1073741824, 0, 0>, length = 4 : i64}}}
// CHECK-NOT: vrc.byte_heap
// CHECK-LABEL: func.func @sum
// CHECK: "udonhl.inttoptr"(%{{.+}}) : (i32) -> !udonhl.ptr<0>
// CHECK: udonhl.typed_heap_store %arg1, "Single"[%{{.+}}] : f32
// CHECK: ^bb1(%[[CURSOR:.+]]: !udonhl.ptr<0>, %{{.+}}: f32):
// CHECK: %[[BITS:.+]] = "udonhl.ptrtoint"(%[[CURSOR]])
// CHECK: %[[QUOTIENT:.+]] = arith.shrsi %[[BITS]], %c2_i32
// CHECK: %[[INDEX:.+]] = arith.addi %[[QUOTIENT]], %c-1_i32
// CHECK: udonhl.typed_heap_load "Single"[%[[INDEX]]] : f32
// CHECK: arith.cmpi ne, %{{.+}}, %{{.+}} : i32
// CHECK: arith.cmpi eq, %{{.+}}, %{{.+}} : i32
module {
  "udonhl.global"() <{sym_name = "w", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, -128, 63, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

  func.func @sum(%count: i32, %value: f32, %slot: i32) -> f32 attributes {vrc.export_id = 1 : i32} {
    %zero = arith.constant 0 : i32
    %four = arith.constant 4 : i32
    %three = arith.constant 3 : i32
    %none = arith.constant 0.0 : f32
    %w = udonhl.address_of @w : !udonhl.ptr<0>
    %index = arith.andi %slot, %three : i32
    %offset = arith.muli %index, %four : i32
    %target = "udonhl.ptr_add"(%w, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%value, %target) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    %length = arith.andi %count, %three : i32
    %bytes = arith.muli %length, %four : i32
    %end = "udonhl.ptr_add"(%w, %bytes) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %end_bits = "udonhl.ptrtoint"(%end) : (!udonhl.ptr<0>) -> i32
    cf.br ^bb1(%w, %none : !udonhl.ptr<0>, f32)
  ^bb1(%cursor: !udonhl.ptr<0>, %total: f32):
    %element = "udonhl.load"(%cursor) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> f32
    %next_total = arith.addf %total, %element : f32
    %next = "udonhl.ptr_add"(%cursor, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %next_bits = "udonhl.ptrtoint"(%next) : (!udonhl.ptr<0>) -> i32
    %more = arith.cmpi ne, %next_bits, %end_bits : i32
    cf.cond_br %more, ^bb1(%next, %next_total : !udonhl.ptr<0>, f32), ^bb2
  ^bb2:
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %null_bits = "udonhl.ptrtoint"(%null) : (!udonhl.ptr<0>) -> i32
    %is_null = arith.cmpi eq, %next_bits, %null_bits : i32
    %flag = arith.uitofp %is_null : i1 to f32
    %result = arith.addf %next_total, %flag : f32
    return %result : f32
  }
}

// -----

// Objects that stay in the raw heap, each with its reason. Every one of them
// would otherwise be split.

// CHECK-NOT: vrc.typed_heaps
// CHECK-DAG: sym_name = "punned"{{.*}}vrc.raw_heap_reason = "reinterpreted_access"
// CHECK-DAG: sym_name = "wide"{{.*}}vrc.raw_heap_reason = "int64_field"
// CHECK-DAG: sym_name = "doubles"{{.*}}vrc.raw_heap_reason = "unsupported_field_type"
// CHECK-DAG: sym_name = "strided"{{.*}}vrc.raw_heap_reason = "inexact_element_index"
// CHECK-DAG: sym_name = "floats"{{.*}}vrc.raw_heap_reason = "shared_with_other_layout"
// CHECK-DAG: sym_name = "pairs"{{.*}}vrc.raw_heap_reason = "shared_with_other_layout"
// CHECK-DAG: sym_name = "filled"{{.*}}vrc.raw_heap_reason = "nonzero_fill"
// CHECK-DAG: sym_name = "partly"{{.*}}vrc.raw_heap_reason = "partial_record_memory_operation"
// CHECK-DAG: sym_name = "exported"{{.*}}vrc.raw_heap_reason = "copy_across_layouts"
// CHECK-DAG: sym_name = "outside"{{.*}}vrc.raw_heap_reason = "escape_to_extern"
// CHECK-NOT: udonhl.typed_heap
module {
  "udonhl.global"() <{sym_name = "punned", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "wide", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 8 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "doubles", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 8 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "strided", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "floats", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "pairs", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "filled", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "partly", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "exported", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "outside", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

  func.func private @sink(!udonhl.ptr<0>)

  func.func @reasons(%index: i32, %value: f32, %choose: i1, %byte: i8) -> i32 attributes {vrc.export_id = 1 : i32} {
    %zero = arith.constant 0 : i32
    %four = arith.constant 4 : i32
    %eight = arith.constant 8 : i32
    %sixteen = arith.constant 16 : i32
    %three = arith.constant 3 : i32
    %slot = arith.andi %index, %three : i32
    %float_offset = arith.muli %slot, %four : i32
    // A float stored and an int loaded over the same bytes.
    %punned = udonhl.address_of @punned : !udonhl.ptr<0>
    %punned_element = "udonhl.ptr_add"(%punned, %float_offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%value, %punned_element) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    %punned_bits = "udonhl.load"(%punned) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    // Fields of a type without a heap.
    %wide = udonhl.address_of @wide : !udonhl.ptr<0>
    %long = "udonhl.load"(%wide) <{alignment = 8 : i64}> : (!udonhl.ptr<0>) -> i64
    %doubles = udonhl.address_of @doubles : !udonhl.ptr<0>
    %double = "udonhl.load"(%doubles) <{alignment = 8 : i64}> : (!udonhl.ptr<0>) -> f64
    // An int at a byte offset the analysis does not know: no element index.
    %strided = udonhl.address_of @strided : !udonhl.ptr<0>
    %strided_element = "udonhl.ptr_add"(%strided, %index) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %strided_word = "udonhl.load"(%strided_element) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    // One address that may be a float array or an array of {float, int}.
    %floats = udonhl.address_of @floats : !udonhl.ptr<0>
    %floats_element = "udonhl.ptr_add"(%floats, %float_offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%value, %floats_element) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    %pairs = udonhl.address_of @pairs : !udonhl.ptr<0>
    %pair_offset = arith.muli %slot, %eight : i32
    %pair = "udonhl.ptr_add"(%pairs, %pair_offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %pair_count = "udonhl.ptr_add"(%pair, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%index, %pair_count) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %either = arith.select %choose, %floats, %pair : !udonhl.ptr<0>
    "udonhl.store"(%value, %either) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    // A nonzero fill of floats.
    %filled = udonhl.address_of @filled : !udonhl.ptr<0>
    %filled_element = "udonhl.ptr_add"(%filled, %float_offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%value, %filled_element) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    "udonhl.memset"(%filled, %byte, %sixteen) : (!udonhl.ptr<0>, i8, i32) -> ()
    // A zero fill of the second half of a record of {int, float}.
    %partly = udonhl.address_of @partly : !udonhl.ptr<0>
    %partly_record = "udonhl.ptr_add"(%partly, %pair_offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%index, %partly_record) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %partly_float = "udonhl.ptr_add"(%partly_record, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%value, %partly_float) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    %zero_byte = arith.constant 0 : i8
    "udonhl.memset"(%partly_float, %zero_byte, %four) : (!udonhl.ptr<0>, i8, i32) -> ()
    // Copied to raw memory.
    %exported = udonhl.address_of @exported : !udonhl.ptr<0>
    %exported_element = "udonhl.ptr_add"(%exported, %float_offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%value, %exported_element) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    %outside = udonhl.address_of @outside : !udonhl.ptr<0>
    "udonhl.memcpy"(%outside, %exported, %sixteen) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    call @sink(%outside) : (!udonhl.ptr<0>) -> ()
    %l = arith.trunci %long : i64 to i32
    %d = arith.fptosi %double : f64 to i32
    %s2 = arith.addi %punned_bits, %l : i32
    %s4 = arith.addi %s2, %d : i32
    %s5 = arith.addi %s4, %strided_word : i32
    return %s5 : i32
  }
}

// -----

// Whole records of split objects are copied and zeroed part by part: one
// udonhl.typed_heap_copy or typed_heap_clear per part, of element counts.
// `x` and `y`, both `struct { int a; float b; } [4]`, have the same layout,
// so their parts follow each other in each heap: `x` is Int32 and Single
// elements 0..3, `y` elements 4..7. `memcpy(y, x, 32)` copies 4 elements of
// each part; the struct assignment `y[i] = x[j]` one element of each part,
// from element j to element 4 + i; `memset(x, 0, 32)` clears 4 of each; and
// `memset(y, 0, n * 8)` clears n of each.

// CHECK-LABEL: module attributes {vrc.typed_heaps = {int32 = {initial_value = array<i32>, length = 8 : i64}, objects = [{bytes = 32 : i64, kind = "global", logical_base = 8 : i64, name = "x", parts = [{base = 0 : i64, fields = [0], heap = "Int32", length = 4 : i64}, {base = 0 : i64, fields = [4], heap = "Single", length = 4 : i64}], stride = 8 : i64}, {bytes = 32 : i64, kind = "global", logical_base = 40 : i64, name = "y", parts = [{base = 4 : i64, fields = [0], heap = "Int32", length = 4 : i64}, {base = 4 : i64, fields = [4], heap = "Single", length = 4 : i64}], stride = 8 : i64}], single = {initial_value = array<i32>, length = 8 : i64}}}
// CHECK-LABEL: func.func @copy_all
// CHECK-DAG: %[[ZERO:.+]] = arith.constant 0 : i32
// CHECK-DAG: %[[FOUR:.+]] = arith.constant 4 : i32
// CHECK: udonhl.typed_heap_copy "Int32"[%[[FOUR]]], [%[[ZERO]]], %[[FOUR]]
// CHECK: udonhl.typed_heap_copy "Single"[%[[FOUR]]], [%[[ZERO]]], %[[FOUR]]
// CHECK-NOT: "udonhl.memcpy"
// CHECK-LABEL: func.func @assign
// CHECK: %[[TO:.+]] = arith.addi %arg0, %c4_i32
// CHECK: udonhl.typed_heap_copy "Int32"[%[[TO]]], [%arg1], %c1_i32
// CHECK: udonhl.typed_heap_copy "Single"[%[[TO]]], [%arg1], %c1_i32
// CHECK-LABEL: func.func @clear
// CHECK: udonhl.typed_heap_clear "Int32"[%c0_i32], %c4_i32
// CHECK: udonhl.typed_heap_clear "Single"[%c0_i32], %c4_i32
// CHECK: udonhl.typed_heap_clear "Int32"[%c4_i32], %arg0
// CHECK: udonhl.typed_heap_clear "Single"[%c4_i32], %arg0
// CHECK-NOT: "udonhl.memset"
module {
  "udonhl.global"() <{sym_name = "x", storage_type = !llvm.array<32 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "y", storage_type = !llvm.array<32 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

  func.func @set(%index: i32, %a: i32, %b: f32) attributes {vrc.export_id = 1 : i32} {
    %three = arith.constant 3 : i32
    %four = arith.constant 4 : i32
    %eight = arith.constant 8 : i32
    %record = arith.andi %index, %three : i32
    %offset = arith.muli %record, %eight : i32
    %x = udonhl.address_of @x : !udonhl.ptr<0>
    %y = udonhl.address_of @y : !udonhl.ptr<0>
    %x_a = "udonhl.ptr_add"(%x, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%a, %x_a) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %x_b = "udonhl.ptr_add"(%x_a, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%b, %x_b) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
    %y_a = "udonhl.ptr_add"(%y, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %y_value = "udonhl.load"(%y_a) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %y_b = "udonhl.ptr_add"(%y_a, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %y_float = "udonhl.load"(%y_b) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> f32
    return
  }

  func.func @copy_all() attributes {vrc.export_id = 2 : i32} {
    %bytes = arith.constant 32 : i32
    %x = udonhl.address_of @x : !udonhl.ptr<0>
    %y = udonhl.address_of @y : !udonhl.ptr<0>
    "udonhl.memcpy"(%y, %x, %bytes) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    return
  }

  // y[to] = x[from] for indices below 4.
  func.func @assign(%to: i32, %from: i32) attributes {vrc.export_id = 3 : i32} {
    %eight = arith.constant 8 : i32
    %x = udonhl.address_of @x : !udonhl.ptr<0>
    %y = udonhl.address_of @y : !udonhl.ptr<0>
    %to_offset = arith.muli %to, %eight : i32
    %from_offset = arith.muli %from, %eight : i32
    %destination = "udonhl.ptr_add"(%y, %to_offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %source = "udonhl.ptr_add"(%x, %from_offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.memmove"(%destination, %source, %eight) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    return
  }

  func.func @clear(%count: i32) attributes {vrc.export_id = 4 : i32} {
    %zero = arith.constant 0 : i8
    %bytes = arith.constant 32 : i32
    %eight = arith.constant 8 : i32
    %x = udonhl.address_of @x : !udonhl.ptr<0>
    "udonhl.memset"(%x, %zero, %bytes) : (!udonhl.ptr<0>, i8, i32) -> ()
    %y = udonhl.address_of @y : !udonhl.ptr<0>
    %size = arith.muli %count, %eight : i32
    "udonhl.memset"(%y, %zero, %size) : (!udonhl.ptr<0>, i8, i32) -> ()
    return
  }
}

// -----

// A once-allocation that the static constructor filled at build time
// (vrc-replace-once-host-allocations, then vrc-evaluate-host-constructors) is
// an initialized global marked vrc.host_allocation, which a scalar pointer
// global names in a relocation of its initializer. It is placed, and the
// pointer global's initializer becomes the logical address of the placed
// object. A scalar pointer global that names any other object keeps that
// object raw.

// CHECK-LABEL: module attributes {
// CHECK-SAME: vrc.typed_heaps = {int32 = {initial_value = array<i32: 0, 1, 4, 9>, length = 4 : i64}, objects = [{bytes = 16 : i64, kind = "global", logical_base = 4 : i64, name = "init.malloc0", parts = [{base = 0 : i64, fields = [0], heap = "Int32", length = 4 : i64}], stride = 4 : i64}]}
// CHECK-NOT: sym_name = "init.malloc0"
// CHECK-DAG: "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 4 : i32, linkage = "internal", storage_type = i32, sym_name = "squares"}> {vrc.raw_heap_reason = "relocated_initializer"}
// CHECK-DAG: sym_name = "words"}> {vrc.raw_heap_reason = "address_in_scalar_initializer"}
// CHECK-DAG: relocations = [{addend = 0 : i32, offset = 0 : i32, symbol = @words}], storage_type = !udonhl.ptr<0>, sym_name = "cursor"
// CHECK-LABEL: func.func @square
// CHECK: udonhl.typed_heap_load "Int32"
module {
  "udonhl.global"() <{sym_name = "init.malloc0", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 1, 0, 0, 0, 4, 0, 0, 0, 9, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 8 : i64}> {vrc.host_allocation = "init:malloc0"} : () -> ()
  "udonhl.global"() <{sym_name = "squares", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64,
    relocations = [{offset = 0 : i32, symbol = @init.malloc0, addend = 0 : i32}]}> : () -> ()
  "udonhl.global"() <{sym_name = "words", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "cursor", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64,
    relocations = [{offset = 0 : i32, symbol = @words, addend = 0 : i32}]}> : () -> ()

  func.func @square(%index: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    %three = arith.constant 3 : i32
    %four = arith.constant 4 : i32
    %masked = arith.andi %index, %three : i32
    %offset = arith.muli %masked, %four : i32
    %cell = udonhl.address_of @squares : !udonhl.ptr<0>
    %table = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %slot = "udonhl.ptr_add"(%table, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %square = "udonhl.load"(%slot) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %cursorCell = udonhl.address_of @cursor : !udonhl.ptr<0>
    %cursor = "udonhl.load"(%cursorCell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %word = "udonhl.ptr_add"(%cursor, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %value = "udonhl.load"(%word) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %sum = arith.addi %square, %value : i32
    return %sum : i32
  }
}
