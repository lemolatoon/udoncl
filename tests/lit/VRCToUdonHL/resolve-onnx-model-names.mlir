// RUN: %vrc-opt --split-input-file --vrc-resolve-onnx-model-names %s | %FileCheck %s

// A session whose model name is a constant string (or a constant offset into
// one) is created by the index of the model of that name.
// CHECK-LABEL: func.func @Initialize
// CHECK: %[[INDEX:.*]] = arith.constant 0 : i32
// CHECK-NEXT: call @udononnxCreateSessionAt(%arg0, %arg1, %[[INDEX]], %arg2)
// CHECK: %[[AGAIN:.*]] = arith.constant 0 : i32
// CHECK-NEXT: call @udononnxCreateSessionAt(%arg0, %arg1, %[[AGAIN]], %arg2)
// CHECK-NOT: call @udononnxCreateSession(
// CHECK: func.func private @udononnxCreateSessionAt(!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
module attributes {
  udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}
} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 117, 110, 101, 116, 0>, linkage = "internal", storage_type = !llvm.array<5 x i8>, sym_name = "unet"}> : () -> ()
  // "xunet": the name starts one byte in.
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 120, 117, 110, 101, 116, 0>, linkage = "internal", storage_type = !llvm.array<6 x i8>, sym_name = "xunet"}> : () -> ()
  func.func private @udononnxCreateSession(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>, %queue: !udonhl.ptr<0>, %session: !udonhl.ptr<0>) attributes {udoncl.export} {
    %c1 = arith.constant 1 : i32
    %name = udonhl.address_of @unet : <0>
    %0 = func.call @udononnxCreateSession(%context, %queue, %name, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %base = udonhl.address_of @xunet : <0>
    %offset = "udonhl.ptr_add"(%base, %c1) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %1 = func.call @udononnxCreateSession(%context, %queue, %offset, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// Without ONNX binding metadata nothing changes.
// CHECK-LABEL: func.func @Initialize
// CHECK: call @udononnxCreateSession(
module {
  func.func private @udononnxCreateSession(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>) attributes {udoncl.export} {
    %0 = func.call @udononnxCreateSession(%context, %context, %context, %context) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// In a Host of several models a session is created by the index of the
// model of its name.
// CHECK-LABEL: func.func @Initialize
// CHECK: %[[VAE:.*]] = arith.constant 1 : i32
// CHECK-NEXT: call @udononnxCreateSessionAt(%arg0, %arg1, %[[VAE]], %arg2)
module attributes {
  udoncl.onnx_bindings = [
    {inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []},
    {inputs = [], model_index = 1 : i32, model_name = "vae", outputs = []}
  ]
} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 118, 97, 101, 0>, linkage = "internal", storage_type = !llvm.array<4 x i8>, sym_name = "vae"}> : () -> ()
  func.func private @udononnxCreateSession(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>, %queue: !udonhl.ptr<0>, %session: !udonhl.ptr<0>) attributes {udoncl.export} {
    %name = udonhl.address_of @vae : <0>
    %0 = func.call @udononnxCreateSession(%context, %queue, %name, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}
