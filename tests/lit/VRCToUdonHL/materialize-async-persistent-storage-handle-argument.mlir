// RUN: %vrc-opt --split-input-file --vrc-lower-host-to-async --async-func-to-async-runtime --vrc-prepare-udon-async-runtime --vrc-lower-udon-async-runtime --vrc-discover-async-persistent-storage --vrc-materialize-async-persistent-storage --vrc-discover-host-rematerialization --vrc-allocate-host-storage %s | %FileCheck %s

// An Int32 array handle (address space 201) used after a suspension is
// spilled under the key of the storage it lives in outside the frame, a
// SystemInt32[] variable (hostStorageKey), not under SystemInt32. As an
// exported entry argument it stays in its fixed ABI parameter storage, like
// a scalar argument: the resumed code reads it directly.

// CHECK: vrc.async_persistent_direct_requests = []
// CHECK-LABEL: func.func @run(%arg0: !vrc.event, %arg1: !udonhl.ptr<201>)
// CHECK-NOT: udonhl.spill_load
// CHECK: call @length(%arg1) : (!udonhl.ptr<201>) -> i32
module {
  func.func private @length(!udonhl.ptr<201>) -> i32

  func.func private @wait_leaf(%event: !vrc.event) -> i32 attributes {
    vrc.async_effect = "may_suspend"
  } {
    %status = vrc.await %event : (!vrc.event) -> i32
    return %status : i32
  }

  func.func @run(%event: !vrc.event, %tokens: !udonhl.ptr<201>) -> i32 attributes {
    vrc.export_id = 1 : i32,
    vrc.parameter_names = ["event", "tokens"],
    vrc.public_name = "Run"
  } {
    %status = func.call @wait_leaf(%event) : (!vrc.event) -> i32
    %count = func.call @length(%tokens) : (!udonhl.ptr<201>) -> i32
    %result = arith.addi %status, %count : i32
    return %result : i32
  }
}

// -----

// A string handle (address space 200) is likewise spilled under the key of
// its SystemString storage.

// CHECK: vrc.async_persistent_direct_requests = []
// CHECK-LABEL: func.func @run(%arg0: !vrc.event, %arg1: !udonhl.ptr<200>)
// CHECK-NOT: udonhl.spill_load
// CHECK: call @measure(%arg1) : (!udonhl.ptr<200>) -> i32
module {
  func.func private @measure(!udonhl.ptr<200>) -> i32

  func.func private @wait_leaf(%event: !vrc.event) -> i32 attributes {
    vrc.async_effect = "may_suspend"
  } {
    %status = vrc.await %event : (!vrc.event) -> i32
    return %status : i32
  }

  func.func @run(%event: !vrc.event, %text: !udonhl.ptr<200>) -> i32 attributes {
    vrc.export_id = 1 : i32,
    vrc.parameter_names = ["event", "text"],
    vrc.public_name = "Run"
  } {
    %status = func.call @wait_leaf(%event) : (!vrc.event) -> i32
    %count = func.call @measure(%text) : (!udonhl.ptr<200>) -> i32
    %result = arith.addi %status, %count : i32
    return %result : i32
  }
}
