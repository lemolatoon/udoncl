// RUN: %vrc-opt --vrc-specialize-host-object-arguments=max-clones-per-function=1 %s | %FileCheck %s --check-prefix=CLONES
// RUN: %vrc-opt --vrc-specialize-host-object-arguments=max-clones-per-function=1 --vrc-place-host-objects %s | %FileCheck %s --check-prefix=CLONES-PLACE
// RUN: %vrc-opt --vrc-specialize-host-object-arguments="max-growth-percent=0 growth-floor=16" %s | %FileCheck %s --check-prefix=GROWTH

// The limits of vrc-specialize-host-object-arguments. Beyond
// `max-clones-per-function` clones of one function, the other call sites
// keep the original (`clone_limit`), and their buffers stay raw as without
// clones. The clones may add at most `max-growth-percent` percent of the
// operations of the function bodies, or `growth-floor` operations; a clone
// that would add more is not made (`clone_growth_limit`).
"udonhl.global"() <{sym_name = "first", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 105, 0, 0, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "second", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 104, 101, 108, 108, 111, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()
"udonhl.global"() <{sym_name = "third", storage_type = !llvm.array<8 x i8>, initial_value = array<i8: 117, 100, 111, 110, 0, 0, 0, 0>, linkage = "internal", address_space = 0 : i32, alignment = 1 : i64}> : () -> ()

// CLONES-LABEL: module attributes {vrc.host_function_clones = {
// CLONES-SAME: clones = [{call_sites = ["lengths:call0"], clone = "measure__first", cloned_from = "measure", combination = [{argument = 0 : i64, objects = ["first"], raw = false}], function = "measure", operations = 11 : i64}]
// CLONES-SAME: fallbacks = [{call_sites = ["lengths:call1", "lengths:call2"], function = "measure", reason = "clone_limit"}]
// CLONES-SAME: max_clones_per_function = 1 : i64
// CLONES: func.func private @measure(
// CLONES: func.func private @measure__first(

// CLONES-PLACE-LABEL: module attributes
// CLONES-PLACE-SAME: objects = [{base = 1 : i64, bytes = 8 : i64, kind = "global", name = "first"}]
// CLONES-PLACE: sym_name = "second"
// CLONES-PLACE-SAME: vrc.raw_heap_reason = "pointer_to_integer"
// CLONES-PLACE: sym_name = "third"
// CLONES-PLACE-SAME: vrc.raw_heap_reason = "pointer_to_integer"

// The function bodies hold 20 operations, so 0 percent leaves the floor of
// 16: one clone of 11 operations fits, a second does not.
// GROWTH-LABEL: module attributes {vrc.host_function_clones = {
// GROWTH-SAME: clones = [{call_sites = ["lengths:call0"], clone = "measure__first", cloned_from = "measure", combination = [{argument = 0 : i64, objects = ["first"], raw = false}], function = "measure", operations = 11 : i64}]
// GROWTH-SAME: fallbacks = [{call_sites = ["lengths:call1", "lengths:call2"], function = "measure", reason = "clone_growth_limit"}]
// GROWTH-SAME: growth_budget = 16 : i64, growth_floor = 16 : i64
// GROWTH-SAME: max_growth_percent = 0 : i64, operations_after = 31 : i64, operations_before = 20 : i64}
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
  %first = udonhl.address_of @first : !udonhl.ptr<0>
  %a = udonhl.call @measure(%first) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %second = udonhl.address_of @second : !udonhl.ptr<0>
  %b = udonhl.call @measure(%second) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %third = udonhl.address_of @third : !udonhl.ptr<0>
  %c = udonhl.call @measure(%third) {call_policy = #udonhl<call_policy normal>} : (!udonhl.ptr<0>) -> i32
  %ab = arith.addi %a, %b : i32
  %sum = arith.addi %ab, %c : i32
  return %sum : i32
}
