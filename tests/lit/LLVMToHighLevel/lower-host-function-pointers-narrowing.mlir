// RUN: %vrc-opt --split-input-file --vrc-lower-host-function-pointers %s | %FileCheck %s

// The candidates of an indirect call are the address-taken functions of its
// signature that can reach its callee: through selects, block arguments, the
// arguments and results of calls, and memory, where two globals never alias.
// @other has the signature of every call but reaches none of them, except the
// one whose callee comes from an integer.

// CHECK-LABEL: llvm.func @apply(
// CHECK-SAME: %[[F:[^:]+]]: !llvm.ptr, %[[X:[^:]+]]: i32) -> i32
// CHECK-NEXT: %[[ID:.+]] = llvm.ptrtoint %[[F]] : !llvm.ptr to i32
// CHECK-NEXT: llvm.call @__udoncl_indirect_call_0(%[[ID]], %[[X]])
// CHECK-LABEL: llvm.func @apply_once(
// CHECK-SAME: %{{[^:]+}}: !llvm.ptr, %[[X:[^:]+]]: i32) -> i32
// CHECK-NEXT: llvm.call @twice(%[[X]]) : (i32) -> i32
// CHECK-LABEL: llvm.func @selected(
// CHECK: llvm.call @__udoncl_indirect_call_0(
// CHECK-LABEL: llvm.func @joined(
// CHECK: llvm.call @__udoncl_indirect_call_0(
// CHECK-LABEL: llvm.func @returned(
// CHECK: llvm.call @thrice(
// CHECK-LABEL: llvm.func @from_first(
// CHECK: llvm.call @twice(
// CHECK-LABEL: llvm.func @from_second(
// CHECK: llvm.call @__udoncl_indirect_call_1(
// CHECK-LABEL: llvm.func @never_stored(
// CHECK-NOT: llvm.call
// CHECK: llvm.return
// CHECK-LABEL: llvm.func @from_integer(
// CHECK: llvm.call @__udoncl_indirect_call_2(
// CHECK-LABEL: llvm.func internal @__udoncl_indirect_call_0(
// CHECK: 1: ^{{[^,]+}},
// CHECK-NEXT: 2: ^
// CHECK-NEXT: ]
// CHECK-LABEL: llvm.func internal @__udoncl_indirect_call_1(
// CHECK: 2: ^{{[^,]+}},
// CHECK-NEXT: 3: ^
// CHECK-NEXT: ]
// CHECK-LABEL: llvm.func internal @__udoncl_indirect_call_2(
// CHECK: 1: ^{{[^,]+}},
// CHECK-NEXT: 2: ^{{[^,]+}},
// CHECK-NEXT: 3: ^
// CHECK-NEXT: ]
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @twice(%x: i32) -> i32 {
    %0 = llvm.add %x, %x : i32
    llvm.return %0 : i32
  }
  llvm.func @thrice(%x: i32) -> i32 {
    %0 = llvm.add %x, %x : i32
    %1 = llvm.add %0, %x : i32
    llvm.return %1 : i32
  }
  llvm.func @other(%x: i32) -> i32 {
    llvm.return %x : i32
  }
  llvm.mlir.global internal constant @first() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<1 x ptr> {
    %0 = llvm.mlir.undef : !llvm.array<1 x ptr>
    %1 = llvm.mlir.addressof @twice : !llvm.ptr
    %2 = llvm.insertvalue %1, %0[0] : !llvm.array<1 x ptr>
    llvm.return %2 : !llvm.array<1 x ptr>
  }
  llvm.mlir.global internal @second() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<2 x ptr> {
    %0 = llvm.mlir.zero : !llvm.array<2 x ptr>
    llvm.return %0 : !llvm.array<2 x ptr>
  }
  llvm.mlir.global internal @spare() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @nothing() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  // Stores of @thrice and @other into @second, and of @other into @spare.
  llvm.func @setup() {
    %s = llvm.mlir.addressof @second : !llvm.ptr
    %t = llvm.mlir.addressof @thrice : !llvm.ptr
    llvm.store %t, %s {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
    %o = llvm.mlir.addressof @other : !llvm.ptr
    %s1 = llvm.getelementptr inbounds %s[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x ptr>
    llvm.store %o, %s1 {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
    %spare = llvm.mlir.addressof @spare : !llvm.ptr
    llvm.store %o, %spare {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
    llvm.return
  }
  // Called with @twice and @thrice.
  llvm.func @apply(%f: !llvm.ptr, %x: i32) -> i32 {
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
  // Called with @twice only.
  llvm.func @apply_once(%f: !llvm.ptr, %x: i32) -> i32 {
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
  llvm.func @use_apply(%x: i32) -> i32 {
    %t = llvm.mlir.addressof @twice : !llvm.ptr
    %h = llvm.mlir.addressof @thrice : !llvm.ptr
    %a = llvm.call @apply(%t, %x) : (!llvm.ptr, i32) -> i32
    %b = llvm.call @apply(%h, %a) : (!llvm.ptr, i32) -> i32
    %c = llvm.call @apply_once(%t, %b) : (!llvm.ptr, i32) -> i32
    llvm.return %c : i32
  }
  llvm.func @selected(%c: i1, %x: i32) -> i32 {
    %t = llvm.mlir.addressof @twice : !llvm.ptr
    %h = llvm.mlir.addressof @thrice : !llvm.ptr
    %f = llvm.select %c, %t, %h : i1, !llvm.ptr
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
  llvm.func @joined(%c: i1, %x: i32) -> i32 {
    %t = llvm.mlir.addressof @twice : !llvm.ptr
    %h = llvm.mlir.addressof @thrice : !llvm.ptr
    llvm.cond_br %c, ^join(%t : !llvm.ptr), ^join(%h : !llvm.ptr)
  ^join(%f: !llvm.ptr):
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
  llvm.func @pick() -> !llvm.ptr {
    %h = llvm.mlir.addressof @thrice : !llvm.ptr
    llvm.return %h : !llvm.ptr
  }
  llvm.func @returned(%x: i32) -> i32 {
    %f = llvm.call @pick() : () -> !llvm.ptr
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
  llvm.func @from_first(%i: i32, %x: i32) -> i32 {
    %g = llvm.mlir.addressof @first : !llvm.ptr
    %p = llvm.getelementptr inbounds %g[0, %i] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<1 x ptr>
    %f = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
  llvm.func @from_second(%i: i32, %x: i32) -> i32 {
    %g = llvm.mlir.addressof @second : !llvm.ptr
    %p = llvm.getelementptr inbounds %g[0, %i] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<2 x ptr>
    %f = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
  // Only ever null: undefined behavior to call.
  llvm.func @never_stored(%x: i32) -> i32 {
    %g = llvm.mlir.addressof @nothing : !llvm.ptr
    %f = llvm.load %g {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
  // An origin that the analysis does not follow: every function of the
  // signature.
  llvm.func @from_integer(%bits: i32, %x: i32) -> i32 {
    %f = llvm.inttoptr %bits : i32 to !llvm.ptr
    %r = llvm.call %f(%x) : !llvm.ptr, (i32) -> i32
    llvm.return %r : i32
  }
}

// -----

// Clang's struct-path TBAA tags tell the fields of a structure apart, also
// through a pointer of unknown origin: `get` (offset 4) and `flush` (offset
// 8) of a `file` have one signature. A global initializer of an identified
// `struct.file` whose layout matches the type descriptor `file` keys its
// entries by field too, and a structure nested at offset 0 of another one
// is the same field. A scalar access (no structure) may be any field.

#root = #llvm.tbaa_root<id = "Simple C/C++ TBAA">
#char = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#root, 0>}>
#any = #llvm.tbaa_type_desc<id = "any pointer", members = {<#char, 0>}>
#int = #llvm.tbaa_type_desc<id = "int", members = {<#char, 0>}>
#file = #llvm.tbaa_type_desc<id = "file", members = {<#int, 0>, <#any, 4>, <#any, 8>}>
#outer = #llvm.tbaa_type_desc<id = "outer", members = {<#file, 0>, <#int, 12>}>
#get = #llvm.tbaa_tag<base_type = #file, access_type = #any, offset = 4>
#flush = #llvm.tbaa_tag<base_type = #file, access_type = #any, offset = 8>
#outer_flush = #llvm.tbaa_tag<base_type = #outer, access_type = #any, offset = 8>
#scalar = #llvm.tbaa_tag<base_type = #any, access_type = #any, offset = 0>

// CHECK-LABEL: llvm.func @call_get(
// CHECK: llvm.call @get_stdin(
// CHECK-LABEL: llvm.func @call_flush(
// CHECK: llvm.call @__udoncl_indirect_call_0(
// CHECK-LABEL: llvm.func @call_outer_flush(
// CHECK: llvm.call @__udoncl_indirect_call_0(
// CHECK-LABEL: llvm.func @call_scalar(
// CHECK: llvm.call @__udoncl_indirect_call_1(
// CHECK-LABEL: llvm.func internal @__udoncl_indirect_call_0(
// CHECK: 2: ^{{[^,]+}},
// CHECK-NEXT: 3: ^
// CHECK-NEXT: ]
// CHECK-LABEL: llvm.func internal @__udoncl_indirect_call_1(
// CHECK: 1: ^{{[^,]+}},
// CHECK-NEXT: 2: ^{{[^,]+}},
// CHECK-NEXT: 3: ^
// CHECK-NEXT: ]
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @get_stdin(%p: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @flush_stdout(%p: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(2 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @flush_string(%p: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(3 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.mlir.global internal @stream() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.struct<"struct.file", (i32, ptr, ptr)> {
    %0 = llvm.mlir.undef : !llvm.struct<"struct.file", (i32, ptr, ptr)>
    %1 = llvm.mlir.constant(0 : i32) : i32
    %2 = llvm.insertvalue %1, %0[0] : !llvm.struct<"struct.file", (i32, ptr, ptr)>
    %3 = llvm.mlir.addressof @get_stdin : !llvm.ptr
    %4 = llvm.insertvalue %3, %2[1] : !llvm.struct<"struct.file", (i32, ptr, ptr)>
    %5 = llvm.mlir.addressof @flush_stdout : !llvm.ptr
    %6 = llvm.insertvalue %5, %4[2] : !llvm.struct<"struct.file", (i32, ptr, ptr)>
    llvm.return %6 : !llvm.struct<"struct.file", (i32, ptr, ptr)>
  }
  // A string file sets only flush, through a pointer.
  llvm.func @open_string(%p: !llvm.ptr) {
    %f = llvm.mlir.addressof @flush_string : !llvm.ptr
    %q = llvm.getelementptr inbounds %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %f, %q {alignment = 4 : i64, tbaa = [#flush]} : !llvm.ptr, !llvm.ptr
    llvm.return
  }
  llvm.func @call_get(%p: !llvm.ptr) -> i32 {
    %q = llvm.getelementptr inbounds %p[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %f = llvm.load %q {alignment = 4 : i64, tbaa = [#get]} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%p) : !llvm.ptr, (!llvm.ptr) -> i32
    llvm.return %r : i32
  }
  llvm.func @call_flush(%p: !llvm.ptr) -> i32 {
    %q = llvm.getelementptr inbounds %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %f = llvm.load %q {alignment = 4 : i64, tbaa = [#flush]} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%p) : !llvm.ptr, (!llvm.ptr) -> i32
    llvm.return %r : i32
  }
  llvm.func @call_outer_flush(%p: !llvm.ptr) -> i32 {
    %q = llvm.getelementptr inbounds %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %f = llvm.load %q {alignment = 4 : i64, tbaa = [#outer_flush]} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%p) : !llvm.ptr, (!llvm.ptr) -> i32
    llvm.return %r : i32
  }
  llvm.func @call_scalar(%p: !llvm.ptr) -> i32 {
    %f = llvm.load %p {alignment = 4 : i64, tbaa = [#scalar]} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%p) : !llvm.ptr, (!llvm.ptr) -> i32
    llvm.return %r : i32
  }
}

// -----

// Clang initializes a global with a literal structure that spells out the
// padding: its entries have the fields of every type descriptor with that
// layout, so `get` (offset 8) and `flush` (offset 12) stay apart.

#root = #llvm.tbaa_root<id = "Simple C/C++ TBAA">
#char = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#root, 0>}>
#any = #llvm.tbaa_type_desc<id = "any pointer", members = {<#char, 0>}>
#short = #llvm.tbaa_type_desc<id = "short", members = {<#char, 0>}>
#int = #llvm.tbaa_type_desc<id = "int", members = {<#char, 0>}>
#file = #llvm.tbaa_type_desc<id = "__file", members = {<#short, 0>, <#char, 2>, <#any, 4>, <#any, 8>, <#any, 12>, <#int, 16>}>
#get = #llvm.tbaa_tag<base_type = #file, access_type = #any, offset = 8>
#flush = #llvm.tbaa_tag<base_type = #file, access_type = #any, offset = 12>

// CHECK-LABEL: llvm.func @call_get(
// CHECK: llvm.call @get_in(
// CHECK-LABEL: llvm.func @call_flush(
// CHECK: llvm.call @flush_out(
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @get_in(%p: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @flush_out(%p: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(2 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.mlir.global internal @streams() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<2 x struct<(i16, i8, i8, ptr, ptr, ptr, i32)>> {
    %0 = llvm.mlir.zero : !llvm.array<2 x struct<(i16, i8, i8, ptr, ptr, ptr, i32)>>
    %1 = llvm.mlir.addressof @get_in : !llvm.ptr
    %2 = llvm.insertvalue %1, %0[0, 4] : !llvm.array<2 x struct<(i16, i8, i8, ptr, ptr, ptr, i32)>>
    %3 = llvm.mlir.addressof @flush_out : !llvm.ptr
    %4 = llvm.insertvalue %3, %2[1, 5] : !llvm.array<2 x struct<(i16, i8, i8, ptr, ptr, ptr, i32)>>
    llvm.return %4 : !llvm.array<2 x struct<(i16, i8, i8, ptr, ptr, ptr, i32)>>
  }
  llvm.func @call_get(%p: !llvm.ptr) -> i32 {
    %q = llvm.getelementptr inbounds %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %f = llvm.load %q {alignment = 4 : i64, tbaa = [#get]} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%p) : !llvm.ptr, (!llvm.ptr) -> i32
    llvm.return %r : i32
  }
  llvm.func @call_flush(%p: !llvm.ptr) -> i32 {
    %q = llvm.getelementptr inbounds %p[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %f = llvm.load %q {alignment = 4 : i64, tbaa = [#flush]} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%p) : !llvm.ptr, (!llvm.ptr) -> i32
    llvm.return %r : i32
  }
}

// -----

// Clang accesses a C function pointer with the TBAA type `any pointer` and a
// data pointer with its own type (`p1 node`, a child of `any pointer`), so
// by strict aliasing a pointer loaded or stored with a data pointer type
// holds no function. The free list of a heap (nano-malloc's) moves its
// pointers, some of them aligned addresses, through such accesses without
// a structure path, which would otherwise read every field and store it, or
// any function, where every load sees it: the `flush` of a `file` on the
// heap keeps its one candidate.

#root = #llvm.tbaa_root<id = "Simple C/C++ TBAA">
#char = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#root, 0>}>
#any = #llvm.tbaa_type_desc<id = "any pointer", members = {<#char, 0>}>
#int = #llvm.tbaa_type_desc<id = "int", members = {<#char, 0>}>
#node = #llvm.tbaa_type_desc<id = "p1 node", members = {<#any, 0>}>
#file = #llvm.tbaa_type_desc<id = "file", members = {<#int, 0>, <#any, 4>, <#any, 8>}>
#get = #llvm.tbaa_tag<base_type = #file, access_type = #any, offset = 4>
#flush = #llvm.tbaa_tag<base_type = #file, access_type = #any, offset = 8>
#link = #llvm.tbaa_tag<base_type = #node, access_type = #node, offset = 0>

// CHECK-LABEL: llvm.func @call_flush(
// CHECK-NOT: __udoncl_indirect_call
// CHECK: llvm.call @flush_stdout(
// CHECK-NOT: __udoncl_indirect_call
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @get_stdin(%p: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @flush_stdout(%p: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(2 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @open(%p: !llvm.ptr) {
    %get = llvm.mlir.addressof @get_stdin : !llvm.ptr
    %flush = llvm.mlir.addressof @flush_stdout : !llvm.ptr
    %q = llvm.getelementptr inbounds %p[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %get, %q {alignment = 4 : i64, tbaa = [#get]} : !llvm.ptr, !llvm.ptr
    %r = llvm.getelementptr inbounds %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %flush, %r {alignment = 4 : i64, tbaa = [#flush]} : !llvm.ptr, !llvm.ptr
    llvm.return
  }
  llvm.func @relink(%from: !llvm.ptr, %to: !llvm.ptr) {
    %next = llvm.load %from {alignment = 4 : i64, tbaa = [#link]} : !llvm.ptr -> !llvm.ptr
    llvm.store %next, %to {alignment = 4 : i64, tbaa = [#link]} : !llvm.ptr, !llvm.ptr
    llvm.return
  }
  // An aligned address, an integer cast to a pointer, which may be any
  // function: stored as a data pointer, it is none.
  llvm.func @align(%from: !llvm.ptr, %to: !llvm.ptr) {
    %bits = llvm.ptrtoint %from : !llvm.ptr to i32
    %mask = llvm.mlir.constant(-8 : i32) : i32
    %aligned_bits = llvm.and %bits, %mask : i32
    %aligned = llvm.inttoptr %aligned_bits : i32 to !llvm.ptr
    llvm.store %aligned, %to {alignment = 4 : i64, tbaa = [#link]} : !llvm.ptr, !llvm.ptr
    llvm.return
  }
  llvm.func @call_flush(%p: !llvm.ptr) -> i32 {
    %q = llvm.getelementptr inbounds %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %f = llvm.load %q {alignment = 4 : i64, tbaa = [#flush]} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%p) : !llvm.ptr, (!llvm.ptr) -> i32
    llvm.return %r : i32
  }
}

// -----

// A local whose address does not escape (only loads, stores, GEPs and
// intrinsics such as va_start and memcpy use it) is reached only through
// its own address, so no access through a pointer of unknown origin aliases
// it. The va_list of a variadic call (vfprintf's) is loaded from one and
// stored into another with a scalar `any pointer` access, which would
// otherwise read every function stored through an unknown pointer and
// store them where every such load sees them.

#root = #llvm.tbaa_root<id = "Simple C/C++ TBAA">
#char = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#root, 0>}>
#any = #llvm.tbaa_type_desc<id = "any pointer", members = {<#char, 0>}>
#int = #llvm.tbaa_type_desc<id = "int", members = {<#char, 0>}>
#file = #llvm.tbaa_type_desc<id = "file", members = {<#int, 0>, <#any, 4>, <#any, 8>}>
#get = #llvm.tbaa_tag<base_type = #file, access_type = #any, offset = 4>
#flush = #llvm.tbaa_tag<base_type = #file, access_type = #any, offset = 8>
#scalar = #llvm.tbaa_tag<base_type = #any, access_type = #any, offset = 0>

// CHECK-LABEL: llvm.func @call_flush(
// CHECK-NOT: __udoncl_indirect_call
// CHECK: llvm.call @flush_stdout(
// CHECK-NOT: __udoncl_indirect_call
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.func @get_stdin(%p: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @flush_stdout(%p: !llvm.ptr) -> i32 {
    %0 = llvm.mlir.constant(2 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @open(%p: !llvm.ptr) {
    %get = llvm.mlir.addressof @get_stdin : !llvm.ptr
    %flush = llvm.mlir.addressof @flush_stdout : !llvm.ptr
    %q = llvm.getelementptr inbounds %p[4] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %get, %q {alignment = 4 : i64, tbaa = [#get]} : !llvm.ptr, !llvm.ptr
    %r = llvm.getelementptr inbounds %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %flush, %r {alignment = 4 : i64, tbaa = [#flush]} : !llvm.ptr, !llvm.ptr
    llvm.return
  }
  llvm.func @print(%p: !llvm.ptr, ...) {
    %one = llvm.mlir.constant(1 : i32) : i32
    %ap = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.intr.vastart %ap : !llvm.ptr
    %list = llvm.load %ap {alignment = 4 : i64, tbaa = [#scalar]} : !llvm.ptr -> !llvm.ptr
    llvm.call @engine(%p, %list) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.intr.vaend %ap : !llvm.ptr
    llvm.return
  }
  llvm.func @engine(%p: !llvm.ptr, %list: !llvm.ptr) {
    %one = llvm.mlir.constant(1 : i32) : i32
    %saved = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %list, %saved {alignment = 4 : i64, tbaa = [#scalar]} : !llvm.ptr, !llvm.ptr
    %copy = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.intr.vacopy %saved to %copy : !llvm.ptr, !llvm.ptr
    llvm.return
  }
  llvm.func @call_flush(%p: !llvm.ptr) -> i32 {
    %q = llvm.getelementptr inbounds %p[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %f = llvm.load %q {alignment = 4 : i64, tbaa = [#flush]} : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %f(%p) : !llvm.ptr, (!llvm.ptr) -> i32
    llvm.return %r : i32
  }
}
