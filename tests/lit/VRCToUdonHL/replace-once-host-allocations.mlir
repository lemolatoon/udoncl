// RUN: %vrc-opt --split-input-file --vrc-replace-once-host-allocations %s | %FileCheck %s

// A malloc or calloc of a constant size that runs at most once in the whole
// program becomes a static object of that size, zero-initialized, when every
// use of its address is traced and typed (docs/architecture/host-typed-heaps.md,
// stage 6). The static constructor that is not an export runs exactly once,
// at build time, and so does a block of it that no cycle contains, and every
// function whose one call is in such a block.

// CHECK-LABEL: module attributes {vrc.host_allocations = [{bytes = 64 : i64, function = "init", kind = "malloc", object = "init.malloc0", once = "static_constructor", site = "init:malloc0"}, {bytes = 48 : i64, function = "fill", kind = "calloc", object = "fill.calloc0", once = "static_constructor", site = "fill:calloc0"}, {bytes = 16 : i64, function = "fill", kind = "malloc", reason = "malloc_not_once", site = "fill:malloc0"}]
// CHECK-DAG: "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, initial_value = array<i8: 0, 0, {{.*}}>, linkage = "internal", storage_type = !llvm.array<64 x i8>, sym_name = "init.malloc0"}> {vrc.host_allocation = "init:malloc0"}
// CHECK-DAG: "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, initial_value = array<i8: 0, 0, {{.*}}>, linkage = "internal", storage_type = !llvm.array<48 x i8>, sym_name = "fill.calloc0"}> {vrc.host_allocation = "fill:calloc0"}
// CHECK-LABEL: func.func @init()
// CHECK-NOT: call @malloc
// CHECK: %[[TABLE:.+]] = udonhl.address_of @init.malloc0 : <0>
// CHECK: "udonhl.store"(%[[TABLE]], %{{.+}})
// CHECK: call @fill(%[[TABLE]])
// CHECK-LABEL: func.func private @fill(
// CHECK: udonhl.address_of @fill.calloc0 : <0>
// CHECK-NOT: call @calloc
// CHECK: ^bb1(
// CHECK: call @malloc(
module {
  "udonhl.global"() <{sym_name = "table", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "pairs", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "scratch", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func private @malloc(i32) -> !udonhl.ptr<0>
  func.func private @calloc(i32, i32) -> !udonhl.ptr<0>
  func.func @init() attributes {vrc.export_id = 1 : i32, vrc.static_constructor, vrc.internal_static_constructor} {
    %bytes = arith.constant 64 : i32
    %table = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    %cell = udonhl.address_of @table : <0>
    "udonhl.store"(%table, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    call @fill(%table) : (!udonhl.ptr<0>) -> ()
    return
  }
  // Called once, from a block of the constructor: its calloc runs once, and
  // the malloc of its loop may run any number of times.
  func.func private @fill(%table: !udonhl.ptr<0>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %four = arith.constant 4 : i32
    %count = arith.constant 16 : i32
    %six = arith.constant 6 : i32
    %eight = arith.constant 8 : i32
    %pairs = call @calloc(%six, %eight) : (i32, i32) -> !udonhl.ptr<0>
    %pairsCell = udonhl.address_of @pairs : <0>
    "udonhl.store"(%pairs, %pairsCell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    cf.br ^bb1(%zero : i32)
  ^bb1(%k: i32):
    %square = arith.muli %k, %k : i32
    %offset = arith.muli %k, %four : i32
    %slot = "udonhl.ptr_add"(%table, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%square, %slot) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %temporary = call @malloc(%count) : (i32) -> !udonhl.ptr<0>
    %scratchCell = udonhl.address_of @scratch : <0>
    "udonhl.store"(%temporary, %scratchCell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %next = arith.addi %k, %one : i32
    %more = arith.cmpi slt, %next, %count : i32
    cf.cond_br %more, ^bb1(%next : i32), ^bb2
  ^bb2:
    return
  }
  func.func @lookup(%index: i32) -> i32 attributes {vrc.export_id = 2 : i32} {
    %four = arith.constant 4 : i32
    %offset = arith.muli %index, %four : i32
    %cell = udonhl.address_of @table : <0>
    %table = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %slot = "udonhl.ptr_add"(%table, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %value = "udonhl.load"(%slot) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %pairsCell = udonhl.address_of @pairs : <0>
    %pairs = "udonhl.load"(%pairsCell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %pair = "udonhl.ptr_add"(%pairs, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %other = "udonhl.load"(%pair) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %sum = arith.addi %value, %other : i32
    return %sum : i32
  }
}

// -----

// Code that may run more than once keeps nano-malloc: an export, a
// constructor that is also an export (U# may call it again), a function
// called twice, and a size that is not a constant.

// CHECK-LABEL: module attributes {vrc.host_allocations = [{bytes = 32 : i64, function = "start", kind = "malloc", reason = "malloc_not_once", site = "start:malloc0"}, {bytes = 8 : i64, function = "twice", kind = "malloc", reason = "malloc_not_once", site = "twice:malloc0"}, {bytes = 32 : i64, function = "each", kind = "malloc", reason = "malloc_not_once", site = "each:malloc0"}, {function = "sized", kind = "malloc", reason = "malloc_dynamic_size", site = "sized:malloc0"}, {function = "sized", kind = "calloc", reason = "malloc_dynamic_size", site = "sized:calloc0"}]
// CHECK-NOT: udonhl.global{{.*}}vrc.host_allocation
// CHECK-COUNT-4: call @malloc(
module {
  "udonhl.global"() <{sym_name = "cell", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func private @malloc(i32) -> !udonhl.ptr<0>
  func.func private @calloc(i32, i32) -> !udonhl.ptr<0>
  func.func @start() attributes {vrc.export_id = 1 : i32, vrc.static_constructor} {
    %bytes = arith.constant 32 : i32
    %block = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    %cell = udonhl.address_of @cell : <0>
    "udonhl.store"(%block, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    call @twice() : () -> ()
    call @twice() : () -> ()
    return
  }
  func.func private @twice() {
    %bytes = arith.constant 8 : i32
    %block = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    %cell = udonhl.address_of @cell : <0>
    "udonhl.store"(%block, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }
  func.func @each() attributes {vrc.export_id = 2 : i32} {
    %bytes = arith.constant 32 : i32
    %block = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    %cell = udonhl.address_of @cell : <0>
    "udonhl.store"(%block, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }
  func.func @sized(%count: i32) attributes {vrc.export_id = 3 : i32} {
    %four = arith.constant 4 : i32
    %block = call @malloc(%count) : (i32) -> !udonhl.ptr<0>
    %cell = udonhl.address_of @cell : <0>
    "udonhl.store"(%block, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %zeroed = call @calloc(%count, %four) : (i32, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%zeroed, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }
}

// -----

// A null guard that is never reset: `if (!cells) cells = calloc(256, 12);`.
// The guard global is stored only by the guarded store, so once it holds the
// non-null static address the allocation cannot run again. It then holds a
// flag instead of the address: the guarded store writes 1, a comparison of
// a loaded value with null stays, and every other use of a loaded value
// dereferences it (an access, an offset or a free), which is undefined for
// null and is the static address otherwise. A free of the static object is a
// no-op.

// CHECK-LABEL: module attributes {vrc.host_allocations = [{bytes = 3072 : i64, function = "guarded", kind = "calloc", object = "guarded.calloc0", once = "null_guard", site = "guarded:calloc0"}]
// CHECK: "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, initial_value = array<i8: 0, {{.*}}>, linkage = "internal", storage_type = !llvm.array<3072 x i8>, sym_name = "guarded.calloc0"}> {vrc.host_allocation = "guarded:calloc0"}
// CHECK-LABEL: func.func @guarded(
// CHECK: %[[CELL:.+]] = udonhl.address_of @cells : <0>
// CHECK: %[[LOADED:.+]] = "udonhl.load"(%[[CELL]])
// CHECK: %[[BITS:.+]] = "udonhl.ptrtoint"(%[[LOADED]])
// CHECK: arith.cmpi eq, %[[BITS]], %{{.+}} : i32
// CHECK: ^bb1:
// CHECK-NOT: call @calloc
// CHECK: %[[ONE:.+]] = arith.constant 1 : i32
// CHECK: %[[FLAG:.+]] = "udonhl.inttoptr"(%[[ONE]])
// CHECK: "udonhl.store"(%[[FLAG]], %[[CELL]])
// CHECK: ^bb2:
// CHECK: %[[OBJECT:.+]] = udonhl.address_of @guarded.calloc0 : <0>
// CHECK: "udonhl.ptr_add"(%[[OBJECT]], %{{.+}})
// CHECK-LABEL: func.func @release(
// CHECK-NOT: call @free
// CHECK: return
module {
  "udonhl.global"() <{sym_name = "cells", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func private @calloc(i32, i32) -> !udonhl.ptr<0>
  func.func private @free(!udonhl.ptr<0>)
  func.func @guarded(%index: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    %zero = arith.constant 0 : i32
    %count = arith.constant 256 : i32
    %size = arith.constant 12 : i32
    %cell = udonhl.address_of @cells : <0>
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %loaded = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %nullBits = "udonhl.ptrtoint"(%null) : (!udonhl.ptr<0>) -> i32
    %bits = "udonhl.ptrtoint"(%loaded) : (!udonhl.ptr<0>) -> i32
    %empty = arith.cmpi eq, %bits, %nullBits : i32
    cf.cond_br %empty, ^bb1, ^bb2
  ^bb1:
    %block = call @calloc(%count, %size) : (i32, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%block, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    cf.br ^bb2
  ^bb2:
    %cells = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %offset = arith.muli %index, %size : i32
    %record = "udonhl.ptr_add"(%cells, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %value = "udonhl.load"(%record) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    %next = arith.addi %value, %index : i32
    "udonhl.store"(%next, %record) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    return %value : i32
  }
  func.func @release() attributes {vrc.export_id = 2 : i32} {
    %cell = udonhl.address_of @cells : <0>
    %cells = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    call @free(%cells) : (!udonhl.ptr<0>) -> ()
    return
  }
}

// -----

// What keeps a once-allocation in nano-malloc: a guard that is reset (`free(p);
// p = NULL;` lets the guarded call run again), a loaded guard pointer that
// is used other than by an access, an offset, a free or a comparison with
// null, a realloc of the block, an escape of its address to an extern, and a
// free that may also free another block.

// CHECK-LABEL: module attributes {vrc.host_allocations = [{bytes = 16 : i64, function = "reset", kind = "malloc", reason = "malloc_not_once", site = "reset:malloc0"}, {bytes = 16 : i64, function = "passed", kind = "malloc", reason = "malloc_guard_pointer_use", site = "passed:malloc0"}, {bytes = 16 : i64, function = "init", kind = "malloc", reason = "malloc_realloc_use", site = "init:malloc0"}, {bytes = 16 : i64, function = "init", kind = "malloc", reason = "escape_to_extern", site = "init:malloc1"}, {bytes = 16 : i64, function = "init", kind = "malloc", reason = "malloc_freed_with_other_memory", site = "init:malloc2"}, {function = "mixed", kind = "malloc", reason = "malloc_dynamic_size", site = "mixed:malloc0"}]
// CHECK-NOT: udonhl.global{{.*}}vrc.host_allocation
// CHECK-COUNT-6: call @malloc(
module {
  "udonhl.global"() <{sym_name = "guard", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "shown", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "grown", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "either", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func private @malloc(i32) -> !udonhl.ptr<0>
  func.func private @realloc(!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  func.func private @free(!udonhl.ptr<0>)
  func.func private @show(!udonhl.ptr<0>)
  func.func @reset() attributes {vrc.export_id = 1 : i32} {
    %zero = arith.constant 0 : i32
    %bytes = arith.constant 16 : i32
    %cell = udonhl.address_of @guard : <0>
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %loaded = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %nullBits = "udonhl.ptrtoint"(%null) : (!udonhl.ptr<0>) -> i32
    %bits = "udonhl.ptrtoint"(%loaded) : (!udonhl.ptr<0>) -> i32
    %empty = arith.cmpi eq, %bits, %nullBits : i32
    cf.cond_br %empty, ^bb1, ^bb2
  ^bb1:
    %block = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%block, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    cf.br ^bb2
  ^bb2:
    return
  }
  func.func @clear() attributes {vrc.export_id = 2 : i32} {
    %zero = arith.constant 0 : i32
    %cell = udonhl.address_of @guard : <0>
    %loaded = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    call @free(%loaded) : (!udonhl.ptr<0>) -> ()
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%null, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }
  func.func @passed() attributes {vrc.export_id = 3 : i32} {
    %zero = arith.constant 0 : i32
    %bytes = arith.constant 16 : i32
    %cell = udonhl.address_of @shown : <0>
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %loaded = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %nullBits = "udonhl.ptrtoint"(%null) : (!udonhl.ptr<0>) -> i32
    %bits = "udonhl.ptrtoint"(%loaded) : (!udonhl.ptr<0>) -> i32
    %present = arith.cmpi ne, %bits, %nullBits : i32
    cf.cond_br %present, ^bb2, ^bb1
  ^bb1:
    %block = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%block, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    cf.br ^bb2
  ^bb2:
    %shown = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    call @show(%shown) : (!udonhl.ptr<0>) -> ()
    return
  }
  func.func @init() attributes {vrc.export_id = 4 : i32, vrc.static_constructor, vrc.internal_static_constructor} {
    %bytes = arith.constant 16 : i32
    %grownBlock = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    %grownCell = udonhl.address_of @grown : <0>
    "udonhl.store"(%grownBlock, %grownCell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %shownBlock = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%bytes, %shownBlock) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    call @show(%shownBlock) : (!udonhl.ptr<0>) -> ()
    %eitherBlock = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    %eitherCell = udonhl.address_of @either : <0>
    "udonhl.store"(%eitherBlock, %eitherCell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }
  func.func @grow(%count: i32) attributes {vrc.export_id = 5 : i32} {
    %cell = udonhl.address_of @grown : <0>
    %block = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %grown = call @realloc(%block, %count) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%grown, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }
  func.func @mixed(%count: i32, %first: i1) attributes {vrc.export_id = 6 : i32} {
    %cell = udonhl.address_of @either : <0>
    %static = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %dynamic = call @malloc(%count) : (i32) -> !udonhl.ptr<0>
    %chosen = arith.select %first, %static, %dynamic : !udonhl.ptr<0>
    call @free(%chosen) : (!udonhl.ptr<0>) -> ()
    return
  }
}

// -----

// The frees are checked as if every free of a static object were already
// gone: nano-malloc's free list would otherwise carry the static object into
// every block malloc returns, and every other free would seem to free it
// too. Here the free of the static object is erased, and the free of a
// block of the allocator, whose malloc returns the arena or the free list,
// stays.

// CHECK-LABEL: module attributes {vrc.host_allocations = [{bytes = 4096 : i64, function = "guarded", kind = "malloc", object = "guarded.malloc0", once = "null_guard", site = "guarded:malloc0"}, {function = "scratch", kind = "malloc", reason = "malloc_dynamic_size", site = "scratch:malloc0"}]
// CHECK-LABEL: func.func @release(
// CHECK-NOT: call @free
// CHECK-LABEL: func.func @scratch(
// CHECK: %[[BLOCK:.+]] = call @malloc(
// CHECK: call @free(%[[BLOCK]])
module {
  "udonhl.global"() <{sym_name = "table", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "free_list", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "arena", storage_type = !llvm.array<64 x i8>, linkage = "internal", address_space = 0 : i32, alignment = 8 : i64}> : () -> ()
  func.func private @malloc(%bytes: i32) -> !udonhl.ptr<0> {
    %zero = arith.constant 0 : i32
    %list = udonhl.address_of @free_list : <0>
    %free = "udonhl.load"(%list) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %arena = udonhl.address_of @arena : <0>
    %empty = arith.cmpi eq, %bytes, %zero : i32
    %block = arith.select %empty, %free, %arena : !udonhl.ptr<0>
    return %block : !udonhl.ptr<0>
  }
  func.func private @free(%block: !udonhl.ptr<0>) {
    %list = udonhl.address_of @free_list : <0>
    "udonhl.store"(%block, %list) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    return
  }
  func.func @guarded(%index: i32) -> i32 attributes {vrc.export_id = 1 : i32} {
    %zero = arith.constant 0 : i32
    %bytes = arith.constant 4096 : i32
    %four = arith.constant 4 : i32
    %cell = udonhl.address_of @table : <0>
    %loaded = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %bits = "udonhl.ptrtoint"(%loaded) : (!udonhl.ptr<0>) -> i32
    %empty = arith.cmpi eq, %bits, %zero : i32
    cf.cond_br %empty, ^bb1, ^bb2
  ^bb1:
    %block = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%block, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    cf.br ^bb2
  ^bb2:
    %table = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %offset = arith.muli %index, %four : i32
    %slot = "udonhl.ptr_add"(%table, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %value = "udonhl.load"(%slot) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    return %value : i32
  }
  func.func @release() attributes {vrc.export_id = 2 : i32} {
    %cell = udonhl.address_of @table : <0>
    %table = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    call @free(%table) : (!udonhl.ptr<0>) -> ()
    return
  }
  func.func @scratch(%bytes: i32, %value: i32) attributes {vrc.export_id = 3 : i32} {
    %block = call @malloc(%bytes) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%value, %block) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    call @free(%block) : (!udonhl.ptr<0>) -> ()
    return
  }
}
