// RUN: %vrc-opt --split-input-file --vrc-place-host-objects %s | %FileCheck %s

// An object whose every access is an i8 load or store through an address the
// points-to analysis traces moves to the Byte heap. Index 0 of the Byte heap
// is reserved, so no object is at the null address; initialized globals come
// next, so the initial image of the Byte heap is one prefix that starts with
// the reserved zero byte. The address of a placed object is its Byte heap
// index, and its accesses are Byte heap accesses.

// CHECK-LABEL: module attributes {vrc.byte_heap = {bytes = 14 : i64, initial_value = array<i8: 0, 7, 8, 9, 10, 0, 1>, objects = [{base = 1 : i64, bytes = 4 : i64, kind = "global", name = "table"}, {base = 5 : i64, bytes = 2 : i64, kind = "global", name = "pair"}, {base = 7 : i64, bytes = 7 : i64, kind = "global", name = "buffer"}]}}
// CHECK-NOT: udonhl.global
// CHECK-LABEL: func.func @copy
// CHECK: %[[TABLE_BASE:.+]] = arith.constant 1 : i32
// CHECK: %[[TABLE:.+]] = "udonhl.inttoptr"(%[[TABLE_BASE]]) : (i32) -> !udonhl.ptr<0>
// CHECK: %[[SOURCE:.+]] = "udonhl.ptr_add"(%[[TABLE]], %arg0)
// CHECK: %[[BYTE:.+]] = udonhl.byte_heap_load %[[SOURCE]] : !udonhl.ptr<0> -> i8
// CHECK: %[[BUFFER_BASE:.+]] = arith.constant 7 : i32
// CHECK: %[[BUFFER:.+]] = "udonhl.inttoptr"(%[[BUFFER_BASE]]) : (i32) -> !udonhl.ptr<0>
// CHECK: %[[TARGET:.+]] = "udonhl.ptr_add"(%[[BUFFER]], %arg1)
// CHECK: udonhl.byte_heap_store %[[BYTE]], %[[TARGET]] : i8, !udonhl.ptr<0>
// CHECK: %[[PAIR_BASE:.+]] = arith.constant 5 : i32
// CHECK: %[[PAIR:.+]] = "udonhl.inttoptr"(%[[PAIR_BASE]]) : (i32) -> !udonhl.ptr<0>
// CHECK: %[[CHOSEN:.+]] = arith.select %{{.+}}, %[[PAIR]], %[[BUFFER]] : !udonhl.ptr<0>
// CHECK: udonhl.byte_heap_load %[[CHOSEN]] : !udonhl.ptr<0> -> i8
// CHECK-NOT: "udonhl.load"
// CHECK-NOT: "udonhl.store"
module {
  "udonhl.global"() <{sym_name = "buffer", storage_type = !llvm.array<7 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "table", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 7, 8, 9, 10>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64, constant}> : () -> ()
  "udonhl.global"() <{sym_name = "pair", storage_type = !llvm.array<2 x i8>, initial_value = array<i8: 0, 1>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

  func.func @copy(%from: i32, %to: i32, %first: i1) -> i8 attributes {vrc.export_id = 1 : i32} {
    %table = udonhl.address_of @table : !udonhl.ptr<0>
    %source = "udonhl.ptr_add"(%table, %from) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %byte = "udonhl.load"(%source) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    %buffer = udonhl.address_of @buffer : !udonhl.ptr<0>
    %target = "udonhl.ptr_add"(%buffer, %to) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%byte, %target) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    // An address that may be one of two placed objects is a Byte heap
    // address either way.
    %pair = udonhl.address_of @pair : !udonhl.ptr<0>
    %chosen = arith.select %first, %pair, %buffer : !udonhl.ptr<0>
    %read = "udonhl.load"(%chosen) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    return %read : i8
  }
}

// -----

// A local byte buffer: the alloca and its lifetime markers go, and the
// buffer is a static range of the Byte heap with no initial image.

// CHECK-LABEL: module attributes {vrc.byte_heap = {bytes = 17 : i64, initial_value = array<i8>, objects = [{base = 1 : i64, bytes = 16 : i64, kind = "alloca", name = "local:alloca0"}]}}
// CHECK-LABEL: func.func @local
// CHECK-NOT: udonhl.alloca
// CHECK-NOT: udonhl.lifetime
// CHECK: %[[BASE:.+]] = arith.constant 1 : i32
// CHECK: %[[LOCAL:.+]] = "udonhl.inttoptr"(%[[BASE]]) : (i32) -> !udonhl.ptr<0>
// CHECK: %[[ELEMENT:.+]] = "udonhl.ptr_add"(%[[LOCAL]], %arg0)
// CHECK: udonhl.byte_heap_store %arg1, %[[ELEMENT]] : i8, !udonhl.ptr<0>
// CHECK: udonhl.byte_heap_load %[[ELEMENT]] : !udonhl.ptr<0> -> i8
// CHECK-NOT: udonhl.lifetime
module {
  func.func @local(%index: i32, %value: i8) -> i8 attributes {vrc.export_id = 1 : i32} {
    %size = arith.constant 16 : i32
    %local = "udonhl.alloca"(%size) <{alignment = 1 : i64}> : (i32) -> !udonhl.ptr<0>
    "udonhl.lifetime_start"(%local, %size) : (!udonhl.ptr<0>, i32) -> ()
    %element = "udonhl.ptr_add"(%local, %index) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%value, %element) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    %read = "udonhl.load"(%element) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    "udonhl.lifetime_end"(%local, %size) : (!udonhl.ptr<0>, i32) -> ()
    return %read : i8
  }
}

// -----

// Objects that stay in the raw heap, each with the reason. Every one of them
// is also accessed by an i8 load or store, which alone would place it. The
// object of words alone is split into the Int32 heap
// (place-host-objects-split.mlir).

// CHECK-NOT: vrc.byte_heap
// CHECK-DAG: sym_name = "escaped"{{.*}}vrc.raw_heap_reason = "escape_to_extern"
// CHECK-DAG: sym_name = "compared"{{.*}}vrc.raw_heap_reason = "pointer_compare"
// CHECK-DAG: sym_name = "counted"{{.*}}vrc.raw_heap_reason = "pointer_to_integer"
// CHECK-DAG: sym_name = "punned"{{.*}}vrc.raw_heap_reason = "reinterpreted_access"
// CHECK-DAG: sym_name = "shared"{{.*}}vrc.raw_heap_reason = "shared_with_raw_memory"
// CHECK-DAG: sym_name = "published"{{.*}}vrc.raw_heap_reason = "address_exposed"
// CHECK-DAG: udonhl.typed_heap_load "Int32"[%{{.+}}] : i32
// CHECK-DAG: sym_name = "unused"{{.*}}vrc.raw_heap_reason = "unaccessed"
// CHECK-DAG: "udonhl.alloca"(%{{.+}}) <{alignment = 1 : i64}> {vrc.object_name = "kept:alloca0", vrc.raw_heap_reason = "escape_to_extern"}
// CHECK-NOT: udonhl.byte_heap
module {
  "udonhl.global"() <{sym_name = "escaped", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "compared", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "counted", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "punned", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "shared", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "published", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "words", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 1, 0, 0, 0, 2, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "unused", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

  func.func private @sink(!udonhl.ptr<0>)

  func.func @reasons(%index: i32, %size: i32, %other: !udonhl.ptr<0>, %choose: i1) -> i32 attributes {vrc.export_id = 1 : i32} {
    %zero = arith.constant 0 : i32
    // Handed to a function without a definition.
    %escaped = udonhl.address_of @escaped : !udonhl.ptr<0>
    %escaped_byte = "udonhl.load"(%escaped) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    call @sink(%escaped) : (!udonhl.ptr<0>) -> ()
    // Compared with an address from outside.
    %compared = udonhl.address_of @compared : !udonhl.ptr<0>
    %compared_byte = "udonhl.load"(%compared) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    %compared_bits = "udonhl.ptrtoint"(%compared) : (!udonhl.ptr<0>) -> i32
    %other_bits = "udonhl.ptrtoint"(%other) : (!udonhl.ptr<0>) -> i32
    %null = arith.cmpi eq, %compared_bits, %other_bits : i32
    // Its address observed as an integer.
    %counted = udonhl.address_of @counted : !udonhl.ptr<0>
    %counted_byte = "udonhl.load"(%counted) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    %counted_bits = "udonhl.ptrtoint"(%counted) : (!udonhl.ptr<0>) -> i32
    // Written as bytes and read as a word over the same bytes.
    %punned = udonhl.address_of @punned : !udonhl.ptr<0>
    %punned_element = "udonhl.ptr_add"(%punned, %index) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %byte = arith.constant 5 : i8
    "udonhl.store"(%byte, %punned_element) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    %punned_word = "udonhl.load"(%punned) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    // A store through an address that is this object or one from outside.
    %shared = udonhl.address_of @shared : !udonhl.ptr<0>
    %either = arith.select %choose, %shared, %other : !udonhl.ptr<0>
    "udonhl.store"(%byte, %either) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    // Its address stored where the analysis loses it.
    %published = udonhl.address_of @published : !udonhl.ptr<0>
    %published_byte = "udonhl.load"(%published) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    "udonhl.store"(%published, %other) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    // Only words: split.
    %words = udonhl.address_of @words : !udonhl.ptr<0>
    %word = "udonhl.load"(%words) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %sum = arith.addi %word, %punned_word : i32
    %flag = arith.extui %null : i1 to i32
    %result = arith.addi %sum, %flag : i32
    return %result : i32
  }

  func.func @kept(%index: i32) -> i8 attributes {vrc.export_id = 2 : i32} {
    %size = arith.constant 8 : i32
    %local = "udonhl.alloca"(%size) <{alignment = 1 : i64}> : (i32) -> !udonhl.ptr<0>
    %element = "udonhl.ptr_add"(%local, %index) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %read = "udonhl.load"(%element) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    call @sink(%local) : (!udonhl.ptr<0>) -> ()
    return %read : i8
  }
}

// -----

// A relocation of another global's initializer that names a placed object
// becomes the Byte heap address: plain little-endian bytes of the image. The
// holder, accessed as a pointer, would be split if its initializer did not
// hold a relocation.

// CHECK-LABEL: module attributes {vrc.byte_heap = {bytes = 5 : i64, initial_value = array<i8: 0, 104, 105, 0, 0>, objects = [{base = 1 : i64, bytes = 4 : i64, kind = "global", name = "text"}]}}
// CHECK-NOT: relocations
// CHECK: initial_value = array<i8: 9, 0, 0, 0, 2, 0, 0, 0>{{.*}}sym_name = "names"{{.*}}vrc.raw_heap_reason = "relocated_initializer"
// CHECK-NOT: relocations
// CHECK-LABEL: func.func @second
// CHECK: udonhl.byte_heap_load
module {
  "udonhl.global"() <{sym_name = "text", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 104, 105, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "names", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 9, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64,
    relocations = [{offset = 4 : i32, symbol = @text, addend = 1 : i32}]}> : () -> ()

  func.func @second(%index: i32) -> i8 attributes {vrc.export_id = 1 : i32} {
    %names = udonhl.address_of @names : !udonhl.ptr<0>
    %four = arith.constant 4 : i32
    %slot = "udonhl.ptr_add"(%names, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %text = "udonhl.load"(%slot) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %element = "udonhl.ptr_add"(%text, %index) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %read = "udonhl.load"(%element) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    return %read : i8
  }
}

// -----

// memcpy, memmove and memset of constant or dynamic size are byte copies:
// an object they reach is placed when each end can only reach Byte heap
// objects or only raw memory, and becomes a Byte heap copy or fill. An end
// in the raw heap (the raw object words, whose copy of a dynamic size is not
// of whole words) is marked raw. A memory operation
// whose address may reach a Byte heap candidate or raw memory at run time
// keeps the candidate raw: bulk_memory_operation for a constant size,
// variable_size_memory_operation otherwise. Once both of those are raw, the
// dynamic copy into either of them is a raw end of a Byte heap copy.

// CHECK-LABEL: module attributes {vrc.byte_heap = {bytes = 25 : i64, initial_value = array<i8: 0, 1, 2, 3, 4, 5, 6, 7, 8>, objects = [{base = 1 : i64, bytes = 8 : i64, kind = "global", name = "source"}, {base = 9 : i64, bytes = 8 : i64, kind = "global", name = "target"}, {base = 17 : i64, bytes = 8 : i64, kind = "global", name = "cleared"}]}}
// CHECK-DAG: sym_name = "words"{{.*}}vrc.raw_heap_reason = "partial_record_memory_operation"
// CHECK-DAG: sym_name = "either"{{.*}}vrc.raw_heap_reason = "bulk_memory_operation"
// CHECK-DAG: sym_name = "either_dynamic"{{.*}}vrc.raw_heap_reason = "variable_size_memory_operation"
// CHECK-LABEL: func.func @bulk
// CHECK: %[[SOURCE_BASE:.+]] = arith.constant 1 : i32
// CHECK: %[[SOURCE:.+]] = "udonhl.inttoptr"(%[[SOURCE_BASE]])
// CHECK: %[[TARGET_BASE:.+]] = arith.constant 9 : i32
// CHECK: %[[TARGET:.+]] = "udonhl.inttoptr"(%[[TARGET_BASE]])
// CHECK: udonhl.byte_heap_copy %[[TARGET]], %[[SOURCE]], %arg0 : !udonhl.ptr<0>, !udonhl.ptr<0>
// CHECK: %[[SHIFTED:.+]] = "udonhl.ptr_add"(%[[TARGET]],
// CHECK: udonhl.byte_heap_copy %[[SHIFTED]], %[[TARGET]], %{{.+}} : !udonhl.ptr<0>, !udonhl.ptr<0>
// CHECK: %[[CLEARED_BASE:.+]] = arith.constant 17 : i32
// CHECK: %[[CLEARED:.+]] = "udonhl.inttoptr"(%[[CLEARED_BASE]])
// CHECK: udonhl.byte_heap_fill %[[CLEARED]], %{{.+}}, %{{.+}} : !udonhl.ptr<0>
// CHECK: %[[INSIDE:.+]] = "udonhl.ptr_add"(%[[CLEARED]], %arg0)
// CHECK: udonhl.byte_heap_fill %[[INSIDE]], %arg2, %arg0 : !udonhl.ptr<0>
// CHECK: %[[WORDS:.+]] = udonhl.address_of @words
// CHECK: udonhl.byte_heap_copy %[[WORDS]], %[[SOURCE]], %{{.+}} {raw_destination} : !udonhl.ptr<0>, !udonhl.ptr<0>
// CHECK: udonhl.byte_heap_copy %[[TARGET]], %[[WORDS]], %arg0 {raw_source} : !udonhl.ptr<0>, !udonhl.ptr<0>
// CHECK: %[[EITHER:.+]] = arith.select
// CHECK: "udonhl.memset"(%[[EITHER]], %arg2, %{{.+}})
// CHECK: %[[DYNAMIC:.+]] = arith.select
// CHECK: udonhl.byte_heap_copy %[[DYNAMIC]], %[[SOURCE]], %arg0 {raw_destination} : !udonhl.ptr<0>, !udonhl.ptr<0>
// CHECK-NOT: "udonhl.memcpy"
// CHECK-NOT: "udonhl.memmove"
module {
  "udonhl.global"() <{sym_name = "target", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "source", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 1, 2, 3, 4, 5, 6, 7, 8>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "cleared", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "words", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 1, 0, 0, 0, 2, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "either", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "either_dynamic", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

  func.func @bulk(%size: i32, %choose: i1, %value: i8) -> i32 attributes {vrc.export_id = 1 : i32} {
    %source = udonhl.address_of @source : !udonhl.ptr<0>
    %target = udonhl.address_of @target : !udonhl.ptr<0>
    // Within the Byte heap, of dynamic and constant size.
    "udonhl.memcpy"(%target, %source, %size) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    %one = arith.constant 1 : i32
    %shifted = "udonhl.ptr_add"(%target, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %five = arith.constant 5 : i32
    "udonhl.memmove"(%shifted, %target, %five) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    %cleared = udonhl.address_of @cleared : !udonhl.ptr<0>
    %zero = arith.constant 0 : i8
    %eight = arith.constant 8 : i32
    "udonhl.memset"(%cleared, %zero, %eight) : (!udonhl.ptr<0>, i8, i32) -> ()
    %inside = "udonhl.ptr_add"(%cleared, %size) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.memset"(%inside, %value, %size) : (!udonhl.ptr<0>, i8, i32) -> ()
    // Between the Byte heap and a raw object.
    %words = udonhl.address_of @words : !udonhl.ptr<0>
    %word = "udonhl.load"(%words) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %four = arith.constant 4 : i32
    "udonhl.memcpy"(%words, %source, %four) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    "udonhl.memcpy"(%target, %words, %size) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    // A destination that is a candidate or a raw object.
    %either = udonhl.address_of @either : !udonhl.ptr<0>
    %either_or_words = arith.select %choose, %either, %words : !udonhl.ptr<0>
    "udonhl.memset"(%either_or_words, %value, %four) : (!udonhl.ptr<0>, i8, i32) -> ()
    %either_dynamic = udonhl.address_of @either_dynamic : !udonhl.ptr<0>
    %dynamic_or_words = arith.select %choose, %either_dynamic, %words : !udonhl.ptr<0>
    "udonhl.memcpy"(%dynamic_or_words, %source, %size) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    return %word : i32
  }
}

// -----

// Comparisons and differences of addresses of one placed object. The Byte
// heap keeps the order and the distance of the bytes of an object, and no
// object is at index 0, so a comparison of two addresses inside one and the
// same object, or with null, and the difference of two addresses inside one
// and the same object give the C result with Byte heap addresses: the
// object is placed, and the ptrtoint, the comparison and the subtraction
// stay as they are. A comparison or difference of addresses of two objects,
// or with an address that may be raw memory, keeps the objects raw.

// CHECK-LABEL: module attributes {vrc.byte_heap = {bytes = 25 : i64, initial_value = array<i8>, objects = [{base = 1 : i64, bytes = 16 : i64, kind = "global", name = "walked"}, {base = 17 : i64, bytes = 8 : i64, kind = "global", name = "nulled"}]}}
// CHECK-DAG: sym_name = "left"{{.*}}vrc.raw_heap_reason = "pointer_compare"
// CHECK-DAG: sym_name = "right"{{.*}}vrc.raw_heap_reason = "pointer_compare"
// CHECK-DAG: sym_name = "apart"{{.*}}vrc.raw_heap_reason = "pointer_to_integer"
// CHECK-DAG: sym_name = "away"{{.*}}vrc.raw_heap_reason = "pointer_to_integer"
// CHECK-DAG: sym_name = "outside"{{.*}}vrc.raw_heap_reason = "pointer_compare"
// CHECK-LABEL: func.func @walk
// CHECK: %[[WALKED:.+]] = "udonhl.inttoptr"(%c1_i32{{.*}}) : (i32) -> !udonhl.ptr<0>
// CHECK: %[[END:.+]] = "udonhl.ptr_add"(%[[WALKED]], %{{.+}})
// CHECK: ^bb1(%[[CURSOR:.+]]: !udonhl.ptr<0>):
// CHECK: udonhl.byte_heap_store %{{.+}}, %[[CURSOR]] : i8, !udonhl.ptr<0>
// CHECK: %[[NEXT:.+]] = "udonhl.ptr_add"(%[[CURSOR]], %{{.+}})
// CHECK: %[[NEXT_BITS:.+]] = "udonhl.ptrtoint"(%[[NEXT]])
// CHECK: %[[END_BITS:.+]] = "udonhl.ptrtoint"(%[[END]])
// CHECK: arith.cmpi ult, %[[NEXT_BITS]], %[[END_BITS]] : i32
// CHECK: %[[STOP_BITS:.+]] = "udonhl.ptrtoint"(%[[NEXT]])
// CHECK: %[[BASE_BITS:.+]] = "udonhl.ptrtoint"(%[[WALKED]])
// CHECK: arith.subi %[[STOP_BITS]], %[[BASE_BITS]] : i32
// CHECK-LABEL: func.func @find
// CHECK: %[[NULLED_BASE:.+]] = arith.constant 17 : i32
// CHECK: %[[NULLED:.+]] = "udonhl.inttoptr"(%[[NULLED_BASE]])
// CHECK: %[[ELEMENT:.+]] = "udonhl.ptr_add"(%[[NULLED]], %arg0)
// CHECK: udonhl.byte_heap_load %[[ELEMENT]] : !udonhl.ptr<0> -> i8
// CHECK: %[[MAYBE:.+]] = arith.select %{{.+}}, %[[ELEMENT]], %{{.+}} : !udonhl.ptr<0>
// CHECK: %[[MAYBE_BITS:.+]] = "udonhl.ptrtoint"(%[[MAYBE]])
// CHECK: arith.cmpi ne, %[[MAYBE_BITS]], %{{.+}} : i32
// CHECK-LABEL: func.func @mixed
module {
  "udonhl.global"() <{sym_name = "walked", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "nulled", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "left", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "right", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "apart", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "away", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "outside", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

  // Writes the bytes from the start while the cursor is below the end, and
  // returns how far it went.
  func.func @walk(%count: i32, %value: i8) -> i32 attributes {vrc.export_id = 1 : i32} {
    %one = arith.constant 1 : i32
    %walked = udonhl.address_of @walked : !udonhl.ptr<0>
    %end = "udonhl.ptr_add"(%walked, %count) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    cf.br ^bb1(%walked : !udonhl.ptr<0>)
  ^bb1(%cursor: !udonhl.ptr<0>):
    "udonhl.store"(%value, %cursor) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    %next = "udonhl.ptr_add"(%cursor, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %next_bits = "udonhl.ptrtoint"(%next) : (!udonhl.ptr<0>) -> i32
    %end_bits = "udonhl.ptrtoint"(%end) : (!udonhl.ptr<0>) -> i32
    %below = arith.cmpi ult, %next_bits, %end_bits : i32
    cf.cond_br %below, ^bb1(%next : !udonhl.ptr<0>), ^bb2
  ^bb2:
    %stop_bits = "udonhl.ptrtoint"(%next) : (!udonhl.ptr<0>) -> i32
    %base_bits = "udonhl.ptrtoint"(%walked) : (!udonhl.ptr<0>) -> i32
    %length = arith.subi %stop_bits, %base_bits : i32
    return %length : i32
  }

  // An address that may be null, tested against null.
  func.func @find(%index: i32, %value: i8) -> i1 attributes {vrc.export_id = 2 : i32} {
    %zero = arith.constant 0 : i32
    %nulled = udonhl.address_of @nulled : !udonhl.ptr<0>
    %element = "udonhl.ptr_add"(%nulled, %index) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %byte = "udonhl.load"(%element) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    %hit = arith.cmpi eq, %byte, %value : i8
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %maybe = arith.select %hit, %element, %null : !udonhl.ptr<0>
    %maybe_bits = "udonhl.ptrtoint"(%maybe) : (!udonhl.ptr<0>) -> i32
    %null_bits = "udonhl.ptrtoint"(%null) : (!udonhl.ptr<0>) -> i32
    %found = arith.cmpi ne, %maybe_bits, %null_bits : i32
    return %found : i1
  }

  // Two objects compared and subtracted, and an object compared with an
  // address from outside.
  func.func @mixed(%other: !udonhl.ptr<0>, %choose: i1, %value: i8) -> i32 attributes {vrc.export_id = 3 : i32} {
    %left = udonhl.address_of @left : !udonhl.ptr<0>
    %right = udonhl.address_of @right : !udonhl.ptr<0>
    "udonhl.store"(%value, %left) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    "udonhl.store"(%value, %right) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    %left_bits = "udonhl.ptrtoint"(%left) : (!udonhl.ptr<0>) -> i32
    %right_bits = "udonhl.ptrtoint"(%right) : (!udonhl.ptr<0>) -> i32
    %same = arith.cmpi eq, %left_bits, %right_bits : i32
    %apart = udonhl.address_of @apart : !udonhl.ptr<0>
    %away = udonhl.address_of @away : !udonhl.ptr<0>
    "udonhl.store"(%value, %apart) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    "udonhl.store"(%value, %away) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    %apart_bits = "udonhl.ptrtoint"(%apart) : (!udonhl.ptr<0>) -> i32
    %away_bits = "udonhl.ptrtoint"(%away) : (!udonhl.ptr<0>) -> i32
    %distance = arith.subi %apart_bits, %away_bits : i32
    %outside = udonhl.address_of @outside : !udonhl.ptr<0>
    "udonhl.store"(%value, %outside) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    %either = arith.select %choose, %outside, %other : !udonhl.ptr<0>
    %either_bits = "udonhl.ptrtoint"(%either) : (!udonhl.ptr<0>) -> i32
    %outside_bits = "udonhl.ptrtoint"(%outside) : (!udonhl.ptr<0>) -> i32
    %outside_below = arith.cmpi ult, %either_bits, %outside_bits : i32
    %a = arith.extui %same : i1 to i32
    %b = arith.extui %outside_below : i1 to i32
    %sum = arith.addi %a, %b : i32
    %result = arith.addi %sum, %distance : i32
    return %result : i32
  }
}
