// RUN: %vrc-opt --verify-each %s > %t
// RUN: %vrc-opt --verify-each %t > %t.reparsed
// RUN: diff %t %t.reparsed

module {
  func.func @transfers(%buffer: !vrc.buffer, %pointer: i32) -> !vrc.event {
    %zero = arith.constant 0 : i32
    %bytes = arith.constant 16 : i32
    %uploaded = vrc.buffer_upload %buffer, %zero, %bytes, %pointer : (!vrc.buffer, i32, i32, i32) -> !vrc.event
    %read = vrc.buffer_readback %buffer, %zero, %bytes, %pointer : (!vrc.buffer, i32, i32, i32) -> !vrc.event
    return %read : !vrc.event
  }
}
