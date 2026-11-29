// RUN: %vrc-opt --split-input-file --vrc-place-host-objects %s | %FileCheck %s

// An object whose every access is an i8 load or store through an address the
// points-to analysis traces moves to the Byte heap. Initialized globals come
// first, so the initial image of the Byte heap is one prefix; the address of
// a placed object is its Byte heap index, and its accesses are Byte heap
// accesses.

// CHECK-LABEL: module attributes {vrc.byte_heap = {bytes = 13 : i64, initial_value = array<i8: 7, 8, 9, 10, 0, 1>, objects = [{base = 0 : i64, bytes = 4 : i64, kind = "global", name = "table"}, {base = 4 : i64, bytes = 2 : i64, kind = "global", name = "pair"}, {base = 6 : i64, bytes = 7 : i64, kind = "global", name = "buffer"}]}}
// CHECK-NOT: udonhl.global
// CHECK-LABEL: func.func @copy
// CHECK: %[[TABLE_BASE:.+]] = arith.constant 0 : i32
// CHECK: %[[TABLE:.+]] = "udonhl.inttoptr"(%[[TABLE_BASE]]) : (i32) -> !udonhl.ptr<0>
// CHECK: %[[SOURCE:.+]] = "udonhl.ptr_add"(%[[TABLE]], %arg0)
// CHECK: %[[BYTE:.+]] = udonhl.byte_heap_load %[[SOURCE]] : !udonhl.ptr<0> -> i8
// CHECK: %[[BUFFER_BASE:.+]] = arith.constant 6 : i32
// CHECK: %[[BUFFER:.+]] = "udonhl.inttoptr"(%[[BUFFER_BASE]]) : (i32) -> !udonhl.ptr<0>
// CHECK: %[[TARGET:.+]] = "udonhl.ptr_add"(%[[BUFFER]], %arg1)
// CHECK: udonhl.byte_heap_store %[[BYTE]], %[[TARGET]] : i8, !udonhl.ptr<0>
// CHECK: %[[PAIR_BASE:.+]] = arith.constant 4 : i32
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

// CHECK-LABEL: module attributes {vrc.byte_heap = {bytes = 16 : i64, initial_value = array<i8>, objects = [{base = 0 : i64, bytes = 16 : i64, kind = "alloca", name = "local:alloca0"}]}}
// CHECK-LABEL: func.func @local
// CHECK-NOT: udonhl.alloca
// CHECK-NOT: udonhl.lifetime
// CHECK: %[[BASE:.+]] = arith.constant 0 : i32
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
// is also accessed by an i8 load or store, which alone would place it.

// CHECK-NOT: vrc.byte_heap
// CHECK-DAG: sym_name = "escaped"{{.*}}vrc.raw_heap_reason = "escape_to_extern"
// CHECK-DAG: sym_name = "compared"{{.*}}vrc.raw_heap_reason = "pointer_compare"
// CHECK-DAG: sym_name = "counted"{{.*}}vrc.raw_heap_reason = "pointer_to_integer"
// CHECK-DAG: sym_name = "punned"{{.*}}vrc.raw_heap_reason = "reinterpreted_access"
// CHECK-DAG: sym_name = "copied"{{.*}}vrc.raw_heap_reason = "variable_size_memory_operation"
// CHECK-DAG: sym_name = "filled"{{.*}}vrc.raw_heap_reason = "bulk_memory_operation"
// CHECK-DAG: sym_name = "shared"{{.*}}vrc.raw_heap_reason = "shared_with_raw_memory"
// CHECK-DAG: sym_name = "published"{{.*}}vrc.raw_heap_reason = "address_exposed"
// CHECK-DAG: sym_name = "words"{{.*}}vrc.raw_heap_reason = "non_byte_access"
// CHECK-DAG: sym_name = "unused"{{.*}}vrc.raw_heap_reason = "unaccessed"
// CHECK-DAG: "udonhl.alloca"(%{{.+}}) <{alignment = 1 : i64}> {vrc.object_name = "kept:alloca0", vrc.raw_heap_reason = "escape_to_extern"}
// CHECK-NOT: udonhl.byte_heap
module {
  "udonhl.global"() <{sym_name = "escaped", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "compared", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "counted", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "punned", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "copied", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "filled", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 1, 2, 3, 4>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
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
    // Compared with null.
    %compared = udonhl.address_of @compared : !udonhl.ptr<0>
    %compared_byte = "udonhl.load"(%compared) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    %compared_bits = "udonhl.ptrtoint"(%compared) : (!udonhl.ptr<0>) -> i32
    %null = arith.cmpi eq, %compared_bits, %zero : i32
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
    // A memcpy of a size that is not a constant.
    %copied = udonhl.address_of @copied : !udonhl.ptr<0>
    %copied_byte = "udonhl.load"(%copied) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    "udonhl.memcpy"(%copied, %escaped, %size) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    // A constant-size memset: a bulk operation the Byte heap has no lowering
    // of yet.
    %filled = udonhl.address_of @filled : !udonhl.ptr<0>
    %filled_byte = "udonhl.load"(%filled) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    %four = arith.constant 4 : i32
    %fill = arith.constant 0 : i8
    "udonhl.memset"(%filled, %fill, %four) : (!udonhl.ptr<0>, i8, i32) -> ()
    // A store through an address that is this object or one from outside.
    %shared = udonhl.address_of @shared : !udonhl.ptr<0>
    %either = arith.select %choose, %shared, %other : !udonhl.ptr<0>
    "udonhl.store"(%byte, %either) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()
    // Its address stored where the analysis loses it.
    %published = udonhl.address_of @published : !udonhl.ptr<0>
    %published_byte = "udonhl.load"(%published) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
    "udonhl.store"(%published, %other) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    // Only words.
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
// becomes the Byte heap address: plain little-endian bytes of the image.

// CHECK-LABEL: module attributes {vrc.byte_heap = {bytes = 4 : i64, initial_value = array<i8: 104, 105, 0, 0>, objects = [{base = 0 : i64, bytes = 4 : i64, kind = "global", name = "text"}]}}
// CHECK-NOT: relocations
// CHECK: initial_value = array<i8: 9, 0, 0, 0, 1, 0, 0, 0>{{.*}}sym_name = "names"{{.*}}vrc.raw_heap_reason = "non_byte_access"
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
