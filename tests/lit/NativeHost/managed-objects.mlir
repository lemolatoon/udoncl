// RUN: %vrc-opt --vrc-lower-host-to-native --verify-each %s | %FileCheck %s

"udonhl.global"() <{alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<200>, sym_name = "message"}> : () -> ()

func.func @remember(%text: !udonhl.ptr<200>) -> i1 {
  %zero = arith.constant 0 : i32
  %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<200>
  %same = "udonhl.ref_cmp"(%text, %null) <{predicate = "ne"}> : (!udonhl.ptr<200>, !udonhl.ptr<200>) -> i1
  %slot = udonhl.address_of @message : !udonhl.ptr<0>
  "udonhl.store"(%text, %slot) <{alignment = 4 : i64}> : (!udonhl.ptr<200>, !udonhl.ptr<0>) -> ()
  return %same : i1
}

func.func @copy(%destination: !udonhl.ptr<201>, %units: !udonhl.ptr<0>, %count: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %slot = udonhl.address_of @message : !udonhl.ptr<0>
  %remembered = "udonhl.load"(%slot) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<200>
  %text = udonhl.string_from_utf16 %units, %count : !udonhl.ptr<0> -> !udonhl.ptr<200>
  %size = "udonhl.string_length"(%text) : (!udonhl.ptr<200>) -> i32
  %length = "udonhl.i32_array_length"(%destination) : (!udonhl.ptr<201>) -> i32
  %unit = "udonhl.string_code_unit"(%remembered, %zero) : (!udonhl.ptr<200>, i32) -> i32
  %index = arith.minsi %size, %length : i32
  "udonhl.i32_array_set"(%destination, %index, %unit) : (!udonhl.ptr<201>, i32, i32) -> ()
  %value = "udonhl.i32_array_get"(%destination, %index) : (!udonhl.ptr<201>, i32) -> i32
  return %value : i32
}

// CHECK-LABEL: func.func @remember(
// CHECK-SAME: %[[TEXT:[^: ]+]]: i32)
// CHECK: arith.cmpi ne, %[[TEXT]], %{{.*}} : i32
// CHECK: call @__vrc_native_object_slot_store(%{{.*}}, %[[TEXT]]) : (i32, i32) -> ()
// CHECK-LABEL: func.func @copy(
// CHECK-SAME: %[[ARRAY:[^: ]+]]: i32, %[[UNITS:[^: ]+]]: i32, %[[COUNT:[^: ]+]]: i32)
// CHECK: %[[REMEMBERED:.*]] = call @__vrc_native_object_slot_load
// CHECK: %[[NEW:.*]] = call @__vrc_native_string_from_utf16(%[[UNITS]], %[[COUNT]])
// CHECK: call @__vrc_native_string_length(%[[NEW]])
// CHECK: call @__vrc_native_i32_array_length(%[[ARRAY]])
// CHECK: call @__vrc_native_string_code_unit(%[[REMEMBERED]], %{{.*}})
// CHECK: call @__vrc_native_i32_array_set(%[[ARRAY]], %{{.*}}, %{{.*}})
// CHECK: call @__vrc_native_i32_array_get(%[[ARRAY]], %{{.*}})
