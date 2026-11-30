// RUN: %vrc-opt --split-input-file --vrc-specialize-host-object-arguments %s | %FileCheck %s
// RUN: %vrc-opt --split-input-file --vrc-specialize-host-object-arguments --vrc-place-host-objects %s | %FileCheck %s --check-prefix=PLACE
// RUN: %vrc-opt --split-input-file --vrc-place-host-objects %s | %FileCheck %s --check-prefix=RAW

// The placement in typed heaps is context-insensitive: a function kept out
// of line and called on two buffers reaches both through one parameter, and
// a difference `p - s` of its addresses then relates two objects, which
// keeps both raw (RAW). vrc-specialize-host-object-arguments clones the
// function per combination of the objects its call sites pass, so that each
// clone sees one buffer and the difference stays within it: both buffers
// move to the Byte heap (PLACE). The original has no call left and is gone.
"udonhl.global"() <{sym_name = "left", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 105, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "right", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 101, 108, 108, 111, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

// CHECK-LABEL: module attributes {vrc.host_function_clones = {
// CHECK-SAME: clones = [{call_sites = ["lengths:call0"], clone = "measure__left", cloned_from = "measure", combination = [{argument = 0 : i64, objects = ["left"]}], function = "measure", operations = 11 : i64}, {call_sites = ["lengths:call1"], clone = "measure__right", cloned_from = "measure", combination = [{argument = 0 : i64, objects = ["right"]}], function = "measure", operations = 11 : i64}]
// CHECK-SAME: fallbacks = []
// CHECK-SAME: growth_budget = 256 : i64, growth_floor = 256 : i64, max_clones_per_function = 8 : i64, max_growth_percent = 25 : i64, operations_after = 28 : i64, operations_before = 17 : i64}
// CHECK-NOT: @measure(
// CHECK: func.func private @measure__left(%{{.*}}: !udonhl.ptr<0>) -> i32 attributes {vrc.no_inline}
// CHECK: func.func private @measure__right(%{{.*}}: !udonhl.ptr<0>) -> i32 attributes {vrc.no_inline}
// CHECK-LABEL: func.func @lengths
// CHECK: udonhl.call @measure__left(
// CHECK: udonhl.call @measure__right(

// PLACE-LABEL: module attributes
// PLACE-SAME: vrc.byte_heap = {bytes = 17 : i64, initial_value = array<i8: 0, 104, 105, 0, 0, 0, 0, 0, 0, 104, 101, 108, 108, 111, 0, 0, 0>, objects = [{base = 1 : i64, bytes = 8 : i64, kind = "global", name = "left"}, {base = 9 : i64, bytes = 8 : i64, kind = "global", name = "right"}]}
// PLACE-LABEL: func.func private @measure__left
// PLACE: udonhl.byte_heap_load
// PLACE-LABEL: func.func private @measure__right
// PLACE: udonhl.byte_heap_load

// RAW-LABEL: module {
// RAW: sym_name = "left"
// RAW-SAME: vrc.raw_heap_reason = "pointer_to_integer"
// RAW: sym_name = "right"
// RAW-SAME: vrc.raw_heap_reason = "pointer_to_integer"
func.func private @measure(%text: !udonhl.ptr<0>) -> i32 attributes {vrc.no_inline} {
  %zero = arith.constant 0 : i8
  %one = arith.constant 1 : i32
  cf.br ^loop(%text : !udonhl.ptr<0>)
^loop(%cursor: !udonhl.ptr<0>):
  %byte = "udonhl.load"(%cursor) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %end = arith.cmpi eq, %byte, %zero : i8
  %next = "udonhl.ptr_add"(%cursor, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  cf.cond_br %end, ^done, ^loop(%next : !udonhl.ptr<0>)
^done:
  %end_bits = "udonhl.ptrtoint"(%cursor) : (!udonhl.ptr<0>) -> i32
  %start_bits = "udonhl.ptrtoint"(%text) : (!udonhl.ptr<0>) -> i32
  %length = arith.subi %end_bits, %start_bits : i32
  return %length : i32
}

func.func @lengths() -> i32 {
  %left = udonhl.address_of @left : !udonhl.ptr<0>
  %first = udonhl.call @measure(%left) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %right = udonhl.address_of @right : !udonhl.ptr<0>
  %second = udonhl.call @measure(%right) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %sum = arith.addi %first, %second : i32
  return %sum : i32
}

// -----

// A buffer that stays raw for a use of its own, its address returned as an
// integer, gets no clone: its combination places nothing, and its call site
// keeps the original, while the placeable buffer gets its clone and moves.
"udonhl.global"() <{sym_name = "left", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 105, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "observed", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

// CHECK-LABEL: module attributes {vrc.host_function_clones = {
// CHECK-SAME: clones = [{call_sites = ["lengths:call0"], clone = "measure__left", cloned_from = "measure", combination = [{argument = 0 : i64, objects = ["left"]}], function = "measure", operations = 11 : i64}]
// CHECK-SAME: fallbacks = [{call_sites = ["observe:call0"], function = "measure", reason = "no_placement_unlocked"}]
// CHECK-SAME: operations_after = 30 : i64, operations_before = 19 : i64}
// CHECK: func.func private @measure(
// CHECK: func.func private @measure__left(
// CHECK-LABEL: func.func @lengths
// CHECK: udonhl.call @measure__left(
// CHECK-LABEL: func.func @observe
// CHECK: udonhl.call @measure(

// PLACE-LABEL: module attributes
// PLACE-SAME: objects = [{base = 1 : i64, bytes = 8 : i64, kind = "global", name = "left"}]
// PLACE: sym_name = "observed"
// PLACE-SAME: vrc.raw_heap_reason = "pointer_to_integer"

// RAW-LABEL: module {
// RAW: sym_name = "left"
// RAW-SAME: vrc.raw_heap_reason = "pointer_to_integer"
func.func private @measure(%text: !udonhl.ptr<0>) -> i32 attributes {vrc.no_inline} {
  %zero = arith.constant 0 : i8
  %one = arith.constant 1 : i32
  cf.br ^loop(%text : !udonhl.ptr<0>)
^loop(%cursor: !udonhl.ptr<0>):
  %byte = "udonhl.load"(%cursor) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %end = arith.cmpi eq, %byte, %zero : i8
  %next = "udonhl.ptr_add"(%cursor, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  cf.cond_br %end, ^done, ^loop(%next : !udonhl.ptr<0>)
^done:
  %end_bits = "udonhl.ptrtoint"(%cursor) : (!udonhl.ptr<0>) -> i32
  %start_bits = "udonhl.ptrtoint"(%text) : (!udonhl.ptr<0>) -> i32
  %length = arith.subi %end_bits, %start_bits : i32
  return %length : i32
}

func.func @lengths() -> i32 {
  %left = udonhl.address_of @left : !udonhl.ptr<0>
  %first = udonhl.call @measure(%left) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  return %first : i32
}

func.func @observe() -> i32 {
  %observed = udonhl.address_of @observed : !udonhl.ptr<0>
  %length = udonhl.call @measure(%observed) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %bits = "udonhl.ptrtoint"(%observed) : (!udonhl.ptr<0>) -> i32
  %sum = arith.addi %length, %bits : i32
  return %sum : i32
}

// -----

// Call sites with the same combination share one clone.
"udonhl.global"() <{sym_name = "left", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 105, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "right", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 101, 108, 108, 111, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

// CHECK-LABEL: module attributes {vrc.host_function_clones = {
// CHECK-SAME: clones = [{call_sites = ["lengths:call0", "lengths:call2"], clone = "measure__left", {{.*}}}, {call_sites = ["lengths:call1"], clone = "measure__right", {{.*}}}]
// CHECK-SAME: fallbacks = []
// CHECK-LABEL: func.func @lengths
// CHECK: udonhl.call @measure__left(
// CHECK: udonhl.call @measure__right(
// CHECK: udonhl.call @measure__left(

// PLACE-LABEL: module attributes
// PLACE-SAME: name = "left"
// PLACE-SAME: name = "right"
func.func private @measure(%text: !udonhl.ptr<0>) -> i32 attributes {vrc.no_inline} {
  %zero = arith.constant 0 : i8
  %one = arith.constant 1 : i32
  cf.br ^loop(%text : !udonhl.ptr<0>)
^loop(%cursor: !udonhl.ptr<0>):
  %byte = "udonhl.load"(%cursor) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %end = arith.cmpi eq, %byte, %zero : i8
  %next = "udonhl.ptr_add"(%cursor, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  cf.cond_br %end, ^done, ^loop(%next : !udonhl.ptr<0>)
^done:
  %end_bits = "udonhl.ptrtoint"(%cursor) : (!udonhl.ptr<0>) -> i32
  %start_bits = "udonhl.ptrtoint"(%text) : (!udonhl.ptr<0>) -> i32
  %length = arith.subi %end_bits, %start_bits : i32
  return %length : i32
}

func.func @lengths() -> i32 {
  %left = udonhl.address_of @left : !udonhl.ptr<0>
  %first = udonhl.call @measure(%left) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %right = udonhl.address_of @right : !udonhl.ptr<0>
  %second = udonhl.call @measure(%right) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %third = udonhl.call @measure(%left) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %sum = arith.addi %first, %second : i32
  %total = arith.addi %sum, %third : i32
  return %total : i32
}

// -----

// The calls inside a clone are specialized in turn: `outer` is cloned per
// buffer, and then the `measure` each clone calls, up to a fixed point.
"udonhl.global"() <{sym_name = "left", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 105, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "right", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 101, 108, 108, 111, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

// CHECK-LABEL: module attributes {vrc.host_function_clones = {
// CHECK-SAME: clones = [{call_sites = ["lengths:call0"], clone = "outer__left", cloned_from = "outer", {{.*}}}, {call_sites = ["lengths:call1"], clone = "outer__right", cloned_from = "outer", {{.*}}}, {call_sites = ["outer__left:call0"], clone = "measure__left", cloned_from = "measure", {{.*}}}, {call_sites = ["outer__right:call0"], clone = "measure__right", cloned_from = "measure", {{.*}}}]
// CHECK-NOT: @measure(
// CHECK-NOT: @outer(
// CHECK: func.func private @measure__left(
// CHECK: func.func private @measure__right(
// CHECK: func.func private @outer__left(
// CHECK: udonhl.call @measure__left(
// CHECK: func.func private @outer__right(
// CHECK: udonhl.call @measure__right(

// PLACE-LABEL: module attributes
// PLACE-SAME: name = "left"
// PLACE-SAME: name = "right"
func.func private @measure(%text: !udonhl.ptr<0>) -> i32 attributes {vrc.no_inline} {
  %zero = arith.constant 0 : i8
  %one = arith.constant 1 : i32
  cf.br ^loop(%text : !udonhl.ptr<0>)
^loop(%cursor: !udonhl.ptr<0>):
  %byte = "udonhl.load"(%cursor) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %end = arith.cmpi eq, %byte, %zero : i8
  %next = "udonhl.ptr_add"(%cursor, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  cf.cond_br %end, ^done, ^loop(%next : !udonhl.ptr<0>)
^done:
  %end_bits = "udonhl.ptrtoint"(%cursor) : (!udonhl.ptr<0>) -> i32
  %start_bits = "udonhl.ptrtoint"(%text) : (!udonhl.ptr<0>) -> i32
  %length = arith.subi %end_bits, %start_bits : i32
  return %length : i32
}

func.func private @outer(%text: !udonhl.ptr<0>) -> i32 attributes {vrc.no_inline} {
  %length = udonhl.call @measure(%text) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  return %length : i32
}

func.func @lengths() -> i32 {
  %left = udonhl.address_of @left : !udonhl.ptr<0>
  %first = udonhl.call @outer(%left) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %right = udonhl.address_of @right : !udonhl.ptr<0>
  %second = udonhl.call @outer(%right) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %sum = arith.addi %first, %second : i32
  return %sum : i32
}

// -----

// A recursive function has no single activation per call site, and a
// function called through a function pointer (`vrc.function_id`) has a call
// site in a dispatcher that merges every indirect call: neither is cloned,
// and the call sites that a clone would have taken are reported.
"udonhl.global"() <{sym_name = "left", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 105, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "right", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 101, 108, 108, 111, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "first", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 105, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "second", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 101, 108, 108, 111, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

// CHECK-LABEL: module attributes {vrc.host_function_clones = {
// CHECK-SAME: clones = []
// CHECK-SAME: fallbacks = [{call_sites = ["lengths:call0", "lengths:call1", "span:call0"], function = "span", reason = "recursive_callee"}, {call_sites = ["lengths:call2", "lengths:call3"], function = "measure", reason = "indirect_call"}]
// CHECK-SAME: operations_after = [[OPERATIONS:[0-9]+]] : i64, operations_before = [[OPERATIONS]] : i64}
// CHECK: func.func private @span(
// CHECK: func.func private @measure(

// PLACE-LABEL: module attributes {{.*}}reason = "recursive_callee"
// PLACE: sym_name = "left"
// PLACE-SAME: vrc.raw_heap_reason = "pointer_compare"
// PLACE: sym_name = "first"
// PLACE-SAME: vrc.raw_heap_reason = "pointer_to_integer"
func.func private @span(%cursor: !udonhl.ptr<0>, %end: !udonhl.ptr<0>) -> i32 attributes {vrc.no_inline} {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %cursor_bits = "udonhl.ptrtoint"(%cursor) : (!udonhl.ptr<0>) -> i32
  %end_bits = "udonhl.ptrtoint"(%end) : (!udonhl.ptr<0>) -> i32
  %done = arith.cmpi eq, %cursor_bits, %end_bits : i32
  cf.cond_br %done, ^stop, ^more
^stop:
  return %zero : i32
^more:
  %byte = "udonhl.load"(%cursor) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %next = "udonhl.ptr_add"(%cursor, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %rest = udonhl.call @span(%next, %end) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  %count = arith.addi %rest, %one : i32
  return %count : i32
}

func.func private @measure(%text: !udonhl.ptr<0>) -> i32 attributes {vrc.no_inline, vrc.function_id = 1 : i32} {
  %zero = arith.constant 0 : i8
  %one = arith.constant 1 : i32
  cf.br ^loop(%text : !udonhl.ptr<0>)
^loop(%cursor: !udonhl.ptr<0>):
  %byte = "udonhl.load"(%cursor) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %end = arith.cmpi eq, %byte, %zero : i8
  %next = "udonhl.ptr_add"(%cursor, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  cf.cond_br %end, ^done, ^loop(%next : !udonhl.ptr<0>)
^done:
  %end_bits = "udonhl.ptrtoint"(%cursor) : (!udonhl.ptr<0>) -> i32
  %start_bits = "udonhl.ptrtoint"(%text) : (!udonhl.ptr<0>) -> i32
  %length = arith.subi %end_bits, %start_bits : i32
  return %length : i32
}

func.func @lengths() -> i32 {
  %eight = arith.constant 8 : i32
  %left = udonhl.address_of @left : !udonhl.ptr<0>
  %left_end = "udonhl.ptr_add"(%left, %eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %a = udonhl.call @span(%left, %left_end) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  %right = udonhl.address_of @right : !udonhl.ptr<0>
  %right_end = "udonhl.ptr_add"(%right, %eight) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  %b = udonhl.call @span(%right, %right_end) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  %first = udonhl.address_of @first : !udonhl.ptr<0>
  %c = udonhl.call @measure(%first) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %second = udonhl.address_of @second : !udonhl.ptr<0>
  %d = udonhl.call @measure(%second) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %ab = arith.addi %a, %b : i32
  %cd = arith.addi %c, %d : i32
  %sum = arith.addi %ab, %cd : i32
  return %sum : i32
}

// -----

// An argument that may reach raw memory, here an address from Udon, marks
// its combination `raw`: both clones read the raw buffer through their
// second parameter and measure one placed buffer through their first.
"udonhl.global"() <{sym_name = "left", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 105, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "right", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 101, 108, 108, 111, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

// CHECK-LABEL: module attributes {vrc.host_function_clones = {
// CHECK-SAME: clones = [{call_sites = ["lengths:call0"], clone = "measure_with__left__raw", cloned_from = "measure_with", combination = [{argument = 0 : i64, objects = ["left"]}, {argument = 1 : i64, objects = [], raw}], function = "measure_with", operations = 12 : i64}, {call_sites = ["lengths:call1"], clone = "measure_with__right__raw", cloned_from = "measure_with", combination = [{argument = 0 : i64, objects = ["right"]}, {argument = 1 : i64, objects = [], raw}], function = "measure_with", operations = 12 : i64}]

// PLACE-LABEL: module attributes
// PLACE-SAME: name = "left"
// PLACE-SAME: name = "right"

// RAW-LABEL: module {
// RAW: sym_name = "left"
// RAW-SAME: vrc.raw_heap_reason = "pointer_to_integer"
func.func private @measure_with(%text: !udonhl.ptr<0>, %other: !udonhl.ptr<0>) -> i32 attributes {vrc.no_inline} {
  %zero = arith.constant 0 : i8
  %one = arith.constant 1 : i32
  cf.br ^loop(%text : !udonhl.ptr<0>)
^loop(%cursor: !udonhl.ptr<0>):
  %byte = "udonhl.load"(%cursor) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  %end = arith.cmpi eq, %byte, %zero : i8
  %next = "udonhl.ptr_add"(%cursor, %one) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
  cf.cond_br %end, ^done, ^loop(%next : !udonhl.ptr<0>)
^done:
  %end_bits = "udonhl.ptrtoint"(%cursor) : (!udonhl.ptr<0>) -> i32
  %start_bits = "udonhl.ptrtoint"(%text) : (!udonhl.ptr<0>) -> i32
  %length = arith.subi %end_bits, %start_bits : i32
  %first = "udonhl.load"(%other) <{alignment = 1 : i64}> : (!udonhl.ptr<0>) -> i8
  return %length : i32
}

func.func @lengths(%other: !udonhl.ptr<0>) -> i32 {
  %left = udonhl.address_of @left : !udonhl.ptr<0>
  %first = udonhl.call @measure_with(%left, %other) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  %right = udonhl.address_of @right : !udonhl.ptr<0>
  %second = udonhl.call @measure_with(%right, %other) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  %sum = arith.addi %first, %second : i32
  return %sum : i32
}
