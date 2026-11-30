// RUN: %vrc-opt --split-input-file --vrc-test-host-points-to %s -o %t | %FileCheck %s

// The points-to analysis of Host memory on UdonHL: every memory access lists
// the (object, base + stride*i) targets its pointer may address, and every
// object whether its address is exposed and whether an untracked operation
// clobbers it.

// A global array indexed at run time: an export's integer parameter is any
// integer, so the address is every 4-byte element.
"udonhl.global"() <{sym_name = "table", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

// CHECK-LABEL: host-points-to function @element
// CHECK-NEXT: load#0 i32: (@table, 0 + 4*i)
// CHECK-NEXT: host-points-to objects
// CHECK-NEXT: @table bytes=16 stores=[]
// CHECK-NEXT: host-points-to unknown-store=false exposed=[] clobbered=[]
func.func @element(%index: i32) -> i32 {
  %table = udonhl.address_of @table : !udonhl.ptr<0>
  %four = arith.constant 4 : i32
  %scaled = arith.muli %index, %four : i32
  %address = "udonhl.ptr_add"(%table, %scaled) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %value = "udonhl.load"(%address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  return %value : i32
}

// -----

// A masked integer keeps the powers of two that divide it: LLVM computes
// `table[index & 15]` as `(index << 2) & 60`, still a multiple of 4, and the
// mask of a multiple of 8 by anything is a multiple of 8.
"udonhl.global"() <{sym_name = "table", storage_type = !llvm.array<64 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

// CHECK-LABEL: host-points-to function @masked
// CHECK-NEXT: load#0 i32: (@table, 0 + 4*i)
// CHECK-NEXT: load#1 i32: (@table, 4 + 8*i)
// CHECK-NEXT: load#2 i32: (@table, 0 + 1*i)
func.func @masked(%index: i32, %mask: i32) -> i32 {
  %table = udonhl.address_of @table : !udonhl.ptr<0>
  %two = arith.constant 2 : i32
  %sixty = arith.constant 60 : i32
  %shifted = arith.shli %index, %two : i32
  %offset = arith.andi %shifted, %sixty : i32
  %address = "udonhl.ptr_add"(%table, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %value = "udonhl.load"(%address) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  %eight = arith.constant 8 : i32
  %four = arith.constant 4 : i32
  %scaled = arith.muli %index, %eight : i32
  %masked = arith.andi %mask, %scaled : i32
  %field_offset = arith.addi %masked, %four : i32
  %field = "udonhl.ptr_add"(%table, %field_offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %other = "udonhl.load"(%field) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  %three = arith.constant 3 : i32
  %odd = arith.andi %index, %three : i32
  %anywhere = "udonhl.ptr_add"(%table, %odd) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %last = "udonhl.load"(%anywhere) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  %sum = arith.addi %value, %other : i32
  %total = arith.addi %sum, %last : i32
  return %total : i32
}

// -----

// Struct fields: a field of one record is an exact offset, a field of an
// element of an array of 12-byte records is strided, and a local record is
// an object of its own.
"udonhl.global"() <{sym_name = "record", storage_type = !llvm.array<12 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "records", storage_type = !llvm.array<36 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

// CHECK-LABEL: host-points-to function @fields
// CHECK-NEXT: store#0 i32: (@record, 8)
// CHECK-NEXT: load#1 f32: (@records, 4 + 12*i)
// CHECK-NEXT: store#2 f32: (@fields.alloca#0, 4)
// CHECK-NEXT: host-points-to objects
// CHECK-NEXT: @record bytes=12 stores=[(8, 4)]
// CHECK-NEXT: @records bytes=36 stores=[]
// CHECK-NEXT: @fields.alloca#0 stores=[(4, 4)]
// CHECK-NEXT: host-points-to unknown-store=false exposed=[] clobbered=[]
func.func @fields(%index: i32) {
  %record = udonhl.address_of @record : !udonhl.ptr<0>
  %eight = arith.constant 8 : i32
  %third = "udonhl.ptr_add"(%record, %eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %one = arith.constant 1 : i32
  "udonhl.store"(%one, %third) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()

  %records = udonhl.address_of @records : !udonhl.ptr<0>
  %twelve = arith.constant 12 : i32
  %scaled = arith.muli %index, %twelve : i32
  %element = "udonhl.ptr_add"(%records, %scaled) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %four = arith.constant 4 : i32
  %second = "udonhl.ptr_add"(%element, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %weight = "udonhl.load"(%second) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> f32

  %local = "udonhl.alloca"(%eight) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
  %local_second = "udonhl.ptr_add"(%local, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  "udonhl.store"(%weight, %local_second) <{alignment = 4 : i64}> : (f32, !udonhl.ptr<0>) -> ()
  return
}

// -----

// A pointer passed through a call: the callee's accesses reach the objects
// of every call site, and a pointer loaded back from a table of handles
// names its record.
"udonhl.global"() <{sym_name = "first", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "second", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "handles", storage_type = !llvm.array<4 x i8>, initial_value = array<i8: 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64,
  relocations = [{offset = 0 : i32, symbol = @second, addend = 4 : i32}]}> : () -> ()

// CHECK-LABEL: host-points-to function @bump
// CHECK-NEXT: load#0 i32: (@first, 4), (@second, 4)
// CHECK-NEXT: store#1 i32: (@first, 4), (@second, 4)
// CHECK-NEXT: host-points-to function @callers
// CHECK-NEXT: load#0 !udonhl.ptr<0>: (@handles, 0)
// CHECK-NEXT: load#1 i32: (@second, 4)
// CHECK-NEXT: host-points-to objects
// CHECK-NEXT: @first bytes=8 stores=[(4, 4)]
// CHECK-NEXT: @second bytes=8 stores=[(4, 4)]
// CHECK-NEXT: @handles bytes=4 stores=[]
// CHECK-NEXT: host-points-to unknown-store=false exposed=[] clobbered=[]
func.func private @bump(%record: !udonhl.ptr<0>) {
  %four = arith.constant 4 : i32
  %count = "udonhl.ptr_add"(%record, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %old = "udonhl.load"(%count) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  %one = arith.constant 1 : i32
  %new = arith.addi %old, %one : i32
  "udonhl.store"(%new, %count) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
  return
}

func.func @callers() -> i32 {
  %first = udonhl.address_of @first : !udonhl.ptr<0>
  call @bump(%first) : (!udonhl.ptr<0>) -> ()
  %handles = udonhl.address_of @handles : !udonhl.ptr<0>
  %handle = "udonhl.load"(%handles) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
  %value = "udonhl.load"(%handle) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  %second = udonhl.address_of @second : !udonhl.ptr<0>
  call @bump(%second) : (!udonhl.ptr<0>) -> ()
  return %value : i32
}

// -----

// Escaping pointers. An address that enters a pure computation the analysis
// does not follow is exposed; one handed to a function without a definition
// is exposed and clobbered, and the store through the address it returns
// lands in some exposed object.
"udonhl.global"() <{sym_name = "hashed", storage_type = i32, initial_value = 1 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "leaked", storage_type = i32, initial_value = 2 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "kept", storage_type = i32, initial_value = 3 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

func.func private @external(!udonhl.ptr<0>) -> !udonhl.ptr<0>

// CHECK-LABEL: host-points-to function @escapes
// CHECK-NEXT: store#0 i32: unknown
// CHECK-NEXT: load#1 i32: (@kept, 0)
// CHECK-NEXT: host-points-to objects
// CHECK-NEXT: @hashed bytes=4 exposed stores=[]
// CHECK-NEXT: @leaked bytes=4 exposed clobbered stores=[]
// CHECK-NEXT: @kept bytes=4 stores=[]
// CHECK-NEXT: host-points-to unknown-store=true exposed=[@hashed, @leaked] clobbered=[@leaked]
func.func @escapes() -> i32 {
  %hashed = udonhl.address_of @hashed : !udonhl.ptr<0>
  %bits = "udonhl.ptrtoint"(%hashed) : (!udonhl.ptr<0>) -> i32
  %mask = arith.constant 255 : i32
  %mixed = arith.xori %bits, %mask : i32
  %leaked = udonhl.address_of @leaked : !udonhl.ptr<0>
  %unknown = call @external(%leaked) : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
  "udonhl.store"(%mixed, %unknown) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
  %kept = udonhl.address_of @kept : !udonhl.ptr<0>
  %value = "udonhl.load"(%kept) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  return %value : i32
}

// -----

// A store through an unknown pointer: an export's pointer parameter comes
// from outside the module, so the store may land in any exposed object. An
// object whose address is stored there is exposed with it.
"udonhl.global"() <{sym_name = "published", storage_type = i32, initial_value = 4 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "unreached", storage_type = i32, initial_value = 5 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

// CHECK-LABEL: host-points-to function @overwrite
// CHECK-NEXT: store#0 !udonhl.ptr<0>: unknown
// CHECK-NEXT: memset#1: unknown
// CHECK-NEXT: load#2 i32: (@unreached, 0)
// CHECK-NEXT: host-points-to objects
// CHECK-NEXT: @published bytes=4 exposed stores=[]
// CHECK-NEXT: @unreached bytes=4 stores=[]
// CHECK-NEXT: host-points-to unknown-store=true exposed=[@published] clobbered=[]
func.func @overwrite(%destination: !udonhl.ptr<0>) -> i32 {
  %published = udonhl.address_of @published : !udonhl.ptr<0>
  "udonhl.store"(%published, %destination) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
  %zero = arith.constant 0 : i8
  %eight = arith.constant 8 : i32
  "udonhl.memset"(%destination, %zero, %eight) : (!udonhl.ptr<0>, i8, i32) -> ()
  %unreached = udonhl.address_of @unreached : !udonhl.ptr<0>
  %value = "udonhl.load"(%unreached) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  return %value : i32
}

// -----

// Accesses and the other uses of addresses. Every load, store and memory
// operation that may reach an object is recorded with the offset class, the
// width and, for a load or store, the type; a variable-size memory operation
// has no width. A use of an address that is neither an access nor a flow
// the analysis follows (an offset, a branch, a call of a defined function, a
// select or a store of the address) is recorded with its reason.
"udonhl.global"() <{sym_name = "bytes", storage_type = !llvm.array<16 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "compared", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "copied", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "masked", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "escaped", storage_type = i32, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

func.func private @sink(!udonhl.ptr<0>)

// CHECK-LABEL: host-points-to function @uses
// CHECK: host-points-to objects
// CHECK-NEXT: @bytes bytes=16 stores=[(0 + 1*i, 1), (4, 8)] accesses=[(load i8, 0 + 1*i, 1), (store i8, 0 + 1*i, 1), (memcpy-from, 0, ?), (memset, 4, 8)] uses=[]
// CHECK-NEXT: @compared bytes=8 stores=[(0 + 1*i, 1)] accesses=[(memcpy-to, 0, ?), (load i32, 4, 4)] uses=[same_object_compare]
// CHECK-NEXT: @copied bytes=8 stores=[] accesses=[] uses=[]
// CHECK-NEXT: @masked bytes=8 stores=[] accesses=[] uses=[pointer_to_integer, masking]
// CHECK-NEXT: @escaped bytes=4 exposed clobbered stores=[] accesses=[] uses=[escape_to_extern]
func.func @uses(%index: i32, %size: i32) -> i1 {
  %bytes = udonhl.address_of @bytes : !udonhl.ptr<0>
  %element = "udonhl.ptr_add"(%bytes, %index) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %byte = "udonhl.load"(%element) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %one = arith.constant 1 : i32
  %next = "udonhl.ptr_add"(%element, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  "udonhl.store"(%byte, %next) <{alignment = 1 : i64}> : (i8, !udonhl.ptr<0>) -> ()

  %compared = udonhl.address_of @compared : !udonhl.ptr<0>
  "udonhl.memcpy"(%compared, %bytes, %size) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
  %four = arith.constant 4 : i32
  %second = "udonhl.ptr_add"(%compared, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %word = "udonhl.load"(%second) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  %bits = "udonhl.ptrtoint"(%compared) : (!udonhl.ptr<0>) -> i32
  %zero = arith.constant 0 : i32
  %null = arith.cmpi eq, %bits, %zero : i32

  %bytes_tail = "udonhl.ptr_add"(%bytes, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %fill = arith.constant 0 : i8
  %eight = arith.constant 8 : i32
  "udonhl.memset"(%bytes_tail, %fill, %eight) : (!udonhl.ptr<0>, i8, i32) -> ()

  %masked = udonhl.address_of @masked : !udonhl.ptr<0>
  %masked_bits = "udonhl.ptrtoint"(%masked) : (!udonhl.ptr<0>) -> i32
  %three = arith.constant 3 : i32
  %alignment = arith.andi %masked_bits, %three : i32

  %escaped = udonhl.address_of @escaped : !udonhl.ptr<0>
  call @sink(%escaped) : (!udonhl.ptr<0>) -> ()
  return %null : i1
}

// -----

// Comparisons and differences of addresses. A comparison of two addresses
// that can only be inside one and the same object, either of which may also
// be null, is a same_object_compare, and the difference of two addresses
// that can only be inside one and the same object a same_object_difference;
// the ptrtoint that feeds only such uses is not a use of its own. A
// comparison or difference of addresses of two objects, or with an address
// the analysis lost, is a pointer_compare or an integer_use after a
// pointer_to_integer, as is a ptrtoint with any other use.
"udonhl.global"() <{sym_name = "walked", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "nulled", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "left", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "right", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "outside", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

// CHECK-LABEL: host-points-to function @compares
// CHECK: host-points-to objects
// CHECK-NEXT: @walked bytes=8 stores=[] accesses=[] uses=[same_object_compare, same_object_compare, same_object_difference, same_object_difference]
// CHECK-NEXT: @nulled bytes=8 stores=[] accesses=[] uses=[same_object_compare]
// CHECK-NEXT: @left bytes=8 stores=[] accesses=[] uses=[pointer_to_integer, pointer_compare, pointer_to_integer, integer_use]
// CHECK-NEXT: @right bytes=8 stores=[] accesses=[] uses=[pointer_to_integer, pointer_compare, pointer_to_integer, integer_use]
// CHECK-NEXT: @outside bytes=8 stores=[] accesses=[] uses=[pointer_to_integer, pointer_to_integer, pointer_compare, pointer_compare]
func.func @compares(%index: i32, %choose: i1, %other: !udonhl.ptr<0>) -> i32 {
  %zero = arith.constant 0 : i32
  %eight = arith.constant 8 : i32
  // Within one object: an address against the end, and the distance.
  %walked = udonhl.address_of @walked : !udonhl.ptr<0>
  %cursor = "udonhl.ptr_add"(%walked, %index) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %end = "udonhl.ptr_add"(%walked, %eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %cursor_bits = "udonhl.ptrtoint"(%cursor) : (!udonhl.ptr<0>) -> i32
  %end_bits = "udonhl.ptrtoint"(%end) : (!udonhl.ptr<0>) -> i32
  %before = arith.cmpi ult, %cursor_bits, %end_bits : i32
  %walked_bits = "udonhl.ptrtoint"(%walked) : (!udonhl.ptr<0>) -> i32
  %distance = arith.subi %cursor_bits, %walked_bits : i32
  // With null: an address that may be null against null.
  %nulled = udonhl.address_of @nulled : !udonhl.ptr<0>
  %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
  %maybe = arith.select %choose, %nulled, %null : !udonhl.ptr<0>
  %maybe_bits = "udonhl.ptrtoint"(%maybe) : (!udonhl.ptr<0>) -> i32
  %null_bits = "udonhl.ptrtoint"(%null) : (!udonhl.ptr<0>) -> i32
  %is_null = arith.cmpi eq, %maybe_bits, %null_bits : i32
  // Two objects.
  %left = udonhl.address_of @left : !udonhl.ptr<0>
  %right = udonhl.address_of @right : !udonhl.ptr<0>
  %left_bits = "udonhl.ptrtoint"(%left) : (!udonhl.ptr<0>) -> i32
  %right_bits = "udonhl.ptrtoint"(%right) : (!udonhl.ptr<0>) -> i32
  %same = arith.cmpi eq, %left_bits, %right_bits : i32
  %left_again = "udonhl.ptrtoint"(%left) : (!udonhl.ptr<0>) -> i32
  %right_again = "udonhl.ptrtoint"(%right) : (!udonhl.ptr<0>) -> i32
  %apart = arith.subi %left_again, %right_again : i32
  // An address the analysis lost.
  %outside = udonhl.address_of @outside : !udonhl.ptr<0>
  %either = arith.select %choose, %outside, %other : !udonhl.ptr<0>
  %either_bits = "udonhl.ptrtoint"(%either) : (!udonhl.ptr<0>) -> i32
  %outside_bits = "udonhl.ptrtoint"(%outside) : (!udonhl.ptr<0>) -> i32
  %outside_same = arith.cmpi eq, %either_bits, %outside_bits : i32
  %a = arith.extui %before : i1 to i32
  %b = arith.extui %is_null : i1 to i32
  %c = arith.extui %same : i1 to i32
  %d = arith.extui %outside_same : i1 to i32
  %s0 = arith.addi %a, %b : i32
  %s1 = arith.addi %s0, %c : i32
  %s2 = arith.addi %s1, %d : i32
  %s3 = arith.addi %s2, %distance : i32
  %s4 = arith.addi %s3, %apart : i32
  return %s4 : i32
}

// -----

// A call of a defined function in UdonHL, `udonhl.call` with the normal
// policy, is followed like `func.call`: its callee's accesses reach the
// objects of every call site, and the call is no use of its own. A call that
// may suspend is not: the suspended callee keeps the address in its frame,
// so the address escapes and the callee's parameter is an address the
// analysis lost.
"udonhl.global"() <{sym_name = "counted", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "recounted", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "suspended", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()

// CHECK-LABEL: host-points-to function @count
// CHECK-NEXT: load#0 i32: (@counted, 4), (@recounted, 4)
// CHECK-NEXT: host-points-to function @wait
// CHECK-NEXT: load#0 i32: unknown
// CHECK-NEXT: host-points-to function @udon_calls
// CHECK-NEXT: host-points-to objects
// CHECK-NEXT: @counted bytes=8 stores=[] accesses=[(load i32, 4, 4)] uses=[]
// CHECK-NEXT: @recounted bytes=8 stores=[] accesses=[(load i32, 4, 4)] uses=[]
// CHECK-NEXT: @suspended bytes=8 exposed clobbered stores=[] accesses=[] uses=[escape_to_extern]
func.func private @count(%record: !udonhl.ptr<0>) -> i32 {
  %four = arith.constant 4 : i32
  %field = "udonhl.ptr_add"(%record, %four) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %value = "udonhl.load"(%field) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  return %value : i32
}

func.func private @wait(%record: !udonhl.ptr<0>) -> i32 attributes {vrc.async_effect = "may_suspend"} {
  %value = "udonhl.load"(%record) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
  return %value : i32
}

func.func @udon_calls() -> i32 attributes {vrc.async_effect = "may_suspend"} {
  %counted = udonhl.address_of @counted : !udonhl.ptr<0>
  %first = udonhl.call @count(%counted) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %recounted = udonhl.address_of @recounted : !udonhl.ptr<0>
  %second = udonhl.call @count(%recounted) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %suspended = udonhl.address_of @suspended : !udonhl.ptr<0>
  %third = udonhl.call @wait(%suspended) {call_policy = #udonhl<call_policy may_suspend>} : (!udonhl.ptr<0>) -> i32
  %sum = arith.addi %first, %second : i32
  %total = arith.addi %sum, %third : i32
  return %total : i32
}
