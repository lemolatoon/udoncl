// RUN: %vrc-opt --vrc-plan-host-device-handle-pipeline %s | %FileCheck %s

// Each live model owns a scratch allocation. Resolving a fixed session index
// must count that model's temporary once instead of walking every switch arm.
// CHECK: vrc.host_device_handle_plan = {buffer_bytes = array<i64: 128, 256>, handles = 2 : i64}
module attributes {
  udoncl.onnx_bindings = [
    {inputs = [], outputs = [], model_index = 0 : i32, model_name = "text"},
    {inputs = [], outputs = [], model_index = 1 : i32, model_name = "image"}
  ]
} {
  "udonhl.global"() <{alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "text_session"}> : () -> ()
  "udonhl.global"() <{alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "image_session"}> : () -> ()
  func.func private @clCreateBuffer(!udonhl.ptr<0>, i64, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> !udonhl.ptr<0>
  func.func private @keep(!udonhl.ptr<0>)

  func.func private @make_text(%model: i32, %context: !udonhl.ptr<0>) -> i32 {
    %zero = arith.constant 0 : i32
    %bytes = arith.constant 128 : i32
    %flags = arith.constant 1 : i64
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %buffer = func.call @clCreateBuffer(%context, %flags, %bytes, %null, %null) : (!udonhl.ptr<0>, i64, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> !udonhl.ptr<0>
    func.call @keep(%buffer) : (!udonhl.ptr<0>) -> ()
    return %zero : i32
  }

  func.func private @make_image(%model: i32, %context: !udonhl.ptr<0>) -> i32 {
    %zero = arith.constant 0 : i32
    %bytes = arith.constant 256 : i32
    %flags = arith.constant 1 : i64
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    %buffer = func.call @clCreateBuffer(%context, %flags, %bytes, %null, %null) : (!udonhl.ptr<0>, i64, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> !udonhl.ptr<0>
    func.call @keep(%buffer) : (!udonhl.ptr<0>) -> ()
    return %zero : i32
  }

  func.func private @udononnxGeneratedCreate(%index: i32, %context: !udonhl.ptr<0>) -> i32 {
    cf.switch %index : i32, [default: ^invalid, 0: ^text, 1: ^image]
  ^text:
    %t = arith.constant 0 : i32
    %a = func.call @make_text(%t, %context) : (i32, !udonhl.ptr<0>) -> i32
    return %a : i32
  ^image:
    %v = arith.constant 0 : i32
    %b = func.call @make_image(%v, %context) : (i32, !udonhl.ptr<0>) -> i32
    return %b : i32
  ^invalid:
    %err = arith.constant 3 : i32
    return %err : i32
  }

  func.func private @udononnxCreateSessionAt(%context: !udonhl.ptr<0>, %queue: !udonhl.ptr<0>, %index: i32, %session: !udonhl.ptr<0>) -> i32 {
    %status = func.call @udononnxGeneratedCreate(%index, %queue) : (i32, !udonhl.ptr<0>) -> i32
    return %status : i32
  }

  func.func @First(%context: !udonhl.ptr<0>, %queue: !udonhl.ptr<0>) -> i32 attributes {udoncl.export} {
    %zero = arith.constant 0 : i32
    %session = udonhl.address_of @text_session : <0>
    %status = func.call @udononnxCreateSessionAt(%context, %queue, %zero, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
    return %status : i32
  }

  func.func @Second(%context: !udonhl.ptr<0>, %queue: !udonhl.ptr<0>) -> i32 attributes {udoncl.export} {
    %one = arith.constant 1 : i32
    %session = udonhl.address_of @image_session : <0>
    %status = func.call @udononnxCreateSessionAt(%context, %queue, %one, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
    return %status : i32
  }
}
