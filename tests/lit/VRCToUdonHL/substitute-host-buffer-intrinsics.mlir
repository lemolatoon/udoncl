// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-substitute-runtime-intrinsics) --verify-each %s > %t.0
// RUN: %FileCheck %s --check-prefix=STAGE0X '--implicit-check-not=@allocate' '--implicit-check-not=@release' '--implicit-check-not=@copy' '--implicit-check-not=@upload' '--implicit-check-not=@readback' < %t.0

// STAGE0X-DAG: vrc.buffer_alloc
// STAGE0X-DAG: vrc.buffer_release
// STAGE0X-DAG: vrc.buffer_copy
// STAGE0X-DAG: vrc.buffer_upload
// STAGE0X-DAG: vrc.buffer_readback

module attributes {vrc.host_stage = "udonhl"} {
  func.func private @allocate(i32, i32) -> (!vrc.buffer, i32) attributes {vrc.intrinsic = "buffer_alloc", vrc.format = "rgba8_unorm", vrc.usage = "storage"}
  func.func private @release(!vrc.buffer) -> i32 attributes {vrc.intrinsic = "buffer_release"}
  func.func private @copy(!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event attributes {vrc.intrinsic = "buffer_copy"}
  func.func private @upload(!vrc.buffer, i32, i32, i32) -> !vrc.event attributes {vrc.intrinsic = "buffer_upload"}
  func.func private @readback(!vrc.buffer, i32, i32, i32) -> !vrc.event attributes {vrc.intrinsic = "buffer_readback"}
  func.func @runtime(%bytes: i32, %source: !vrc.buffer, %zero: i32, %pointer: i32) -> !vrc.event {
    %destination, %status = udonhl.call @allocate(%zero, %bytes) {call_policy = #udonhl<call_policy normal>} : (i32, i32) -> (!vrc.buffer, i32)
    %copied = udonhl.call @copy(%source, %destination, %zero, %zero, %bytes) {call_policy = #udonhl<call_policy normal>} : (!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event
    %uploaded = udonhl.call @upload(%destination, %zero, %bytes, %pointer) {call_policy = #udonhl<call_policy normal>} : (!vrc.buffer, i32, i32, i32) -> !vrc.event
    %read = udonhl.call @readback(%destination, %zero, %bytes, %pointer) {call_policy = #udonhl<call_policy normal>} : (!vrc.buffer, i32, i32, i32) -> !vrc.event
    %released = udonhl.call @release(%destination) {call_policy = #udonhl<call_policy normal>} : (!vrc.buffer) -> i32
    return %read : !vrc.event
  }
}
