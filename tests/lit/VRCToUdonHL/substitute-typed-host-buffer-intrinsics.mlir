// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-host-to-udonhl,vrc-substitute-runtime-intrinsics) --verify-each %s > %t.1
// RUN: %FileCheck %s --check-prefix=STAGE1X '--implicit-check-not=func.call ' '--implicit-check-not=udonhl.call ' < %t.1

// STAGE1X-DAG: vrc.buffer_alloc
// STAGE1X-DAG: vrc.buffer_release
// STAGE1X-DAG: vrc.buffer_copy
// STAGE1X-DAG: vrc.buffer_upload
// STAGE1X-DAG: vrc.buffer_readback

module {
  func.func private @allocate(i32, i32) -> (!vrc.buffer, i32) attributes {vrc.intrinsic = "buffer_alloc", vrc.format = "rgba8_unorm", vrc.usage = "storage"}
  func.func private @release(!vrc.buffer) -> i32 attributes {vrc.intrinsic = "buffer_release"}
  func.func private @copy(!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event attributes {vrc.intrinsic = "buffer_copy"}
  func.func private @upload(!vrc.buffer, i32, i32, i32) -> !vrc.event attributes {vrc.intrinsic = "buffer_upload"}
  func.func private @readback(!vrc.buffer, i32, i32, i32) -> !vrc.event attributes {vrc.intrinsic = "buffer_readback"}
  func.func @runtime(%bytes: i32, %source: !vrc.buffer, %zero: i32, %pointer: i32) -> !vrc.event {
    %destination, %status = func.call @allocate(%zero, %bytes) : (i32, i32) -> (!vrc.buffer, i32)
    %copied = func.call @copy(%source, %destination, %zero, %zero, %bytes) : (!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event
    %uploaded = func.call @upload(%destination, %zero, %bytes, %pointer) : (!vrc.buffer, i32, i32, i32) -> !vrc.event
    %read = func.call @readback(%destination, %zero, %bytes, %pointer) : (!vrc.buffer, i32, i32, i32) -> !vrc.event
    %released = func.call @release(%destination) : (!vrc.buffer) -> i32
    return %read : !vrc.event
  }
}
