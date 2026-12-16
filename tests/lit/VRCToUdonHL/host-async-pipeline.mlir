// Common async lowering.
// RUN: %vrc-opt --vrc-lower-host-to-async %s > %t.0
// RUN: %FileCheck %s --check-prefix=COMMON '--implicit-check-not=func.call @wait_child' '--implicit-check-not=vrc.await ' < %t.0

// Async runtime conversion.
// RUN: %vrc-opt --vrc-lower-host-to-async --async-func-to-async-runtime %s > %t.runtime
// RUN: %FileCheck %s --check-prefix=CALL < %t.runtime

// Parallel coroutine calls.
// RUN: %python %S/Inputs/mutate-host-async.py parallel-call < %t.runtime > %t.invalid
// RUN: not %vrc-opt --vrc-prepare-udon-async-runtime %t.invalid 2>&1 | %FileCheck %s --check-prefix=ERROR2

// Escaped coroutine result.
// RUN: %python %S/Inputs/mutate-host-async.py escaping-call < %t.runtime > %t.invalid
// RUN: not %vrc-opt --vrc-prepare-udon-async-runtime %t.invalid 2>&1 | %FileCheck %s --check-prefix=ERROR3

// Prepare the structured runtime.
// RUN: %vrc-opt --vrc-prepare-udon-async-runtime %t.runtime > %t.prepared

// Discover persistent requests.
// RUN: %vrc-opt --vrc-discover-async-persistent-storage %t.prepared > %t.inventory
// RUN: %FileCheck %s --check-prefix=DISCOVER < %t.inventory

// Discovery is idempotent.
// RUN: %vrc-opt --vrc-discover-async-persistent-storage %t.inventory > %t.6
// RUN: diff %t.inventory %t.6

// Stale discovery receipt.
// RUN: %python %S/Inputs/mutate-host-async.py stale-discovery < %t.inventory > %t.invalid
// RUN: not %vrc-opt --vrc-discover-async-persistent-storage %t.invalid 2>&1 | %FileCheck %s --check-prefix=ERROR7

// Missing persistent definition.
// RUN: %python %S/Inputs/mutate-host-async.py missing-frame-store < %t.prepared > %t.invalid
// RUN: not %vrc-opt --vrc-discover-async-persistent-storage %t.invalid 2>&1 | %FileCheck %s --check-prefix=ERROR8

// Plan and allocate prepared Host storage.
// RUN: %vrc-opt --vrc-lower-host-to-async --async-func-to-async-runtime --vrc-prepare-udon-async-runtime --vrc-discover-async-persistent-storage --vrc-allocate-host-storage --vrc-analyze-host-storage %s > %t.9
// RUN: %FileCheck %s --check-prefix=PLAN '--implicit-check-not=async.runtime.store ' '--implicit-check-not=async.runtime.load ' '--implicit-check-not=async.runtime.await_and_resume ' '--implicit-check-not=async.runtime.is_error ' '--implicit-check-not=async.runtime.set_available ' '--implicit-check-not=async.runtime.set_error ' '--implicit-check-not=vrc.async_spill_pc' '--implicit-check-not=vrc.async_reload_pc' < %t.9
// RUN: %FileCheck %s --check-prefix=FRAME < %t.9

// Lower the Udon structured runtime.
// RUN: %vrc-opt --vrc-lower-host-to-async --async-func-to-async-runtime --vrc-prepare-udon-async-runtime --vrc-lower-udon-async-runtime %s > %t.13
// RUN: %FileCheck %s --check-prefix=LOWER '--implicit-check-not=async.coro.' '--implicit-check-not=async.runtime.' '--implicit-check-not=vrc.event_as_async' '--implicit-check-not=presplitcoroutine' '--implicit-check-not="udonhl.async_resume"' < %t.13

// Materialize persistent requests.
// RUN: %vrc-opt --vrc-discover-async-persistent-storage --vrc-materialize-async-persistent-storage --vrc-discover-host-rematerialization --vrc-allocate-host-storage %t.13 > %t.materialized
// RUN: %FileCheck %s --check-prefix=MATERIALIZE '--implicit-check-not=udonhl.spill_store' '--implicit-check-not=udonhl.spill_load' '--implicit-check-not=vrc.async_spill_slots' '--implicit-check-not=vrc.async_live_spill_slots' < %t.materialized

// Materialization is idempotent.
// RUN: %vrc-opt --vrc-materialize-async-persistent-storage %t.materialized > %t.15
// RUN: diff %t.materialized %t.15

// Invalid recipe alternative.
// RUN: %python %S/Inputs/mutate-host-async.py invalid-recipe < %t.inventory > %t.invalid
// RUN: not %vrc-opt --vrc-materialize-async-persistent-storage %t.invalid 2>&1 | %FileCheck %s --check-prefix=ERROR16

// Wrong frame compatibility index.
// RUN: %python %S/Inputs/mutate-host-async.py wrong-frame-index < %t.inventory > %t.invalid
// RUN: not %vrc-opt --vrc-materialize-async-persistent-storage %t.invalid 2>&1 | %FileCheck %s --check-prefix=ERROR17

// Untagged frame access.
// RUN: %python %S/Inputs/mutate-host-async.py untagged-frame < %t.inventory > %t.invalid
// RUN: not %vrc-opt --vrc-materialize-async-persistent-storage %t.invalid 2>&1 | %FileCheck %s --check-prefix=ERROR18

// Incomplete completion receipt.
// RUN: %python %S/Inputs/mutate-host-async.py incomplete-receipt < %t.materialized > %t.invalid
// RUN: not %vrc-opt --vrc-materialize-async-persistent-storage %t.invalid 2>&1 | %FileCheck %s --check-prefix=ERROR19

// Lower materialized operations to assembly.
// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %t.materialized > %t.20
// RUN: %FileCheck %s --check-prefix=ASSEMBLY '--implicit-check-not=udonhl.spill_store' '--implicit-check-not=udonhl.spill_load' '--implicit-check-not=typed_spill_arrays' '--implicit-check-not=__vrc_spill_bank_' '--implicit-check-not=__vrc_spill_index' < %t.20

// COMMON-DAG: async.func private @wait_leaf
// COMMON-DAG: -> !async.token
// COMMON-DAG: async.func private @wait_child
// COMMON-DAG: async.func private @wait_middle
// COMMON-DAG: async.func private @wait_colored
// COMMON-DAG: async.func private @wait_i64
// COMMON-DAG: -> !async.value<i32>
// COMMON-DAG: vrc.event_as_async
// COMMON-DAG: await %
// COMMON-DAG: async.func @run
// COMMON-DAG: call @wait_child
// COMMON-DAG: vrc.export_id = 1 : i32
// CALL-DAG: %3 = call @wait_child(%arg0, %arg1) : (!vrc.event, i32) -> !async.value<i32>
// ERROR2: error: parallel coroutine calls are not supported by the Udon Host model
// ERROR3: error: coroutine result escapes the supported structured Udon call/await sequence
// DISCOVER-DAG: vrc.async_persistent_request_version = 1 : i32
// DISCOVER-DAG: vrc.async_persistent_requests
// DISCOVER-DAG: legal_alternatives = ["direct"]
// DISCOVER-DAG: member_value_ids = [
// DISCOVER-DAG: priority =
// ERROR7: error: stale async persistent discovery receipt
// ERROR8: error: async persistent request lacks definition or reload
// PLAN-DAG: func.func private @wait_leaf
// PLAN-DAG: func.func private @wait_child
// PLAN-DAG: func.func private @wait_middle
// PLAN-DAG: func.func private @wait_colored
// PLAN-DAG: func.func private @wait_i64
// PLAN-DAG: func.func @run
// PLAN-DAG: call @wait_child
// PLAN-DAG: async.coro.suspend
// PLAN-DAG: vrc.async_object_state_encoding = {available = 1 : i32, error = -1 : i32, pending = 0 : i32}
// PLAN-DAG: vrc.async_frame_id
// PLAN-DAG: vrc.async_resume_pc
// PLAN-DAG: vrc.async_spill_slot_count = 3 : i32
// PLAN-DAG: vrc.async_persistent_request_version = 1 : i32
// PLAN-DAG: vrc.async_persistent_requests
// PLAN-DAG: vrc.async_persistent_request_id =
// PLAN-DAG: legal_alternatives = ["direct"]
// PLAN-DAG: member_value_ids = [
// PLAN-DAG: priority =
// PLAN-DAG: vrc.async_object_count = 3 : i32
// PLAN-DAG: vrc.async_live_object_ids
// PLAN-DAG: object_id = 4 : i32
// PLAN-DAG: vrc.async_live_spill_slots = array<i32: 0, 1>
// PLAN-DAG: placement = "typed_spill_array"
// PLAN-DAG: interferes_with = array<i32:
// PLAN-DAG: vrc.async_pc_symbol = @__udoncl_async_frame_3_pc
// PLAN-DAG: sym_name = "__udoncl_async_frame_3_pc"
// PLAN-DAG: storage_key = "SystemInt64"
// PLAN-DAG: state_symbol = @__udoncl_async_object_
// PLAN-DAG: waiter_frame_symbol = @__udoncl_async_object_
// PLAN-DAG: waiter_pc_symbol = @__udoncl_async_object_
// PLAN-DAG: payload_symbol = @__udoncl_async_object_
// PLAN-DAG: call @wait_leaf(
// PLAN-DAG: async.runtime.create {vrc.async_result_object_ids = array<i32: 4>} : !async.token
// PLAN-DAG: call @wait_middle(%arg0, %arg1) {vrc.async_result_object_ids = array<i32: 2>}
// PLAN-DAG: vrc.async_object_state_reset
// PLAN-DAG: vrc.async_object_waiter_frame_store
// PLAN-DAG: vrc.async_object_waiter_pc_store
// PLAN-DAG: vrc.async_object_waiter_frame_load
// PLAN-DAG: vrc.async_object_waiter_pc_load
// PLAN-DAG: vrc.async_object_waiter_clear
// PLAN-DAG: "udonhl.async_resume"
// PLAN-DAG: "udonhl.async_resume_point"
// PLAN-DAG: vrc.async_resume_routes
// PLAN-DAG: vrc.async_object_payload_store
// PLAN-DAG: vrc.async_object_payload_load
// PLAN-DAG: vrc.async_object_set_available
// PLAN-DAG: vrc.async_object_set_error
// PLAN-DAG: vrc.async_object_ready_state_load
// PLAN-DAG: vrc.async_object_state_load
// PLAN-DAG: vrc.async_frame_store
// PLAN-DAG: vrc.async_frame_load
// PLAN-DAG: vrc.host_storage_placement_version = 1 : i32
// PLAN-DAG: classification = "async_persistent"
// PLAN-DAG: classification = "async_object"
// PLAN-DAG: placement = "legacy_raw"
// PLAN-DAG: vrc.async_pc_store = 2 : i32
// PLAN-DAG: : (i32, !udonhl.ptr<0>) -> ()
// PLAN-DAG: udonhl.spill_load
// PLAN-DAG: alignment = 8 : i64, initial_value = 0 : i64
// PLAN-DAG: : (i64, !udonhl.ptr<0>) -> ()
// FRAME-LABEL: func.func private @wait_colored(
// FRAME-SAME: [[LIVE:%arg[0-9]+]]: i32)
// FRAME: udonhl.spill_store [[LIVE]][[[#COLOR:]]]
// FRAME-SAME: vrc.async_frame_store
// FRAME-NOT: [[LIVE]]
// FRAME: udonhl.spill_load[[[#COLOR]]]
// FRAME-SAME: vrc.async_frame_load
// FRAME-NOT: [[LIVE]]
// FRAME-LABEL: func.func private @wait_i64(
// LOWER-DAG: vrc.async_stage = "udon-static-v1"
// LOWER-DAG: vrc.async_callee_result_object_ids
// LOWER-DAG: "udonhl.async_bind_event"
// LOWER-DAG: call @__udoncl_async_resume_dispatch
// LOWER-DAG: "udonhl.async_enter"
// LOWER-DAG: "udonhl.async_resume_point"
// LOWER-DAG: vrc.async_resume_routes
// LOWER-DAG: func.func @__udoncl_async_complete
// LOWER-DAG: vrc.compiler_async_completion
// LOWER-DAG: vrc.udon_event = "__udoncl_async_complete"
// MATERIALIZE-DAG: vrc.async_persistent_materialization_version = 2 : i32
// MATERIALIZE-DAG: vrc.async_persistent_direct_requests
// MATERIALIZE-DAG: canonical_value_id =
// MATERIALIZE-DAG: physical_type =
// MATERIALIZE-DAG: interferes_with = [
// ERROR16: error: invalid async persistent materialization request
// ERROR17: error: async persistent request lacks unique frame aliases
// ERROR18: error: invalid marked async persistent frame access
// ERROR19: error: invalid async persistent completion receipt
// ASSEMBLY: {{^}}

module {
  func.func private @wait_leaf(%event: !vrc.event) attributes {
    vrc.async_effect = "may_suspend"
  } {
    %status = vrc.await %event : (!vrc.event) -> i32
    return
  }

  func.func private @wait_child(%event: !vrc.event, %value: i32) -> i32 attributes {
    vrc.async_effect = "may_suspend"
  } {
    func.call @wait_leaf(%event) : (!vrc.event) -> ()
    %status = vrc.await %event : (!vrc.event) -> i32
    %result = arith.addi %value, %status : i32
    return %result : i32
  }

  func.func private @wait_middle(%event: !vrc.event, %value: i32) -> i32 {
    %result = func.call @wait_child(%event, %value)
      : (!vrc.event, i32) -> i32
    return %result : i32
  }

  func.func private @wait_colored(%event: !vrc.event, %value: i32) -> i32 attributes {
    vrc.async_effect = "may_suspend"
  } {
    %first = vrc.await %event : (!vrc.event) -> i32
    %between = arith.addi %value, %first : i32
    %second = vrc.await %event : (!vrc.event) -> i32
    %result = arith.addi %between, %second : i32
    return %result : i32
  }

  func.func private @wait_i64(%event: !vrc.event, %value: i64) -> i64 attributes {
    vrc.async_effect = "may_suspend"
  } {
    %status = vrc.await %event : (!vrc.event) -> i32
    return %value : i64
  }

  func.func @run(%event: !vrc.event, %value: i32) -> i32 attributes {
    vrc.export_id = 1 : i32,
    vrc.parameter_names = ["event", "value"],
    vrc.public_name = "Run"
  } {
    %result = func.call @wait_middle(%event, %value)
      : (!vrc.event, i32) -> i32
    return %result : i32
  }
}
