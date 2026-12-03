// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-resolve-onnx-tensor-names %s

// A name only known at run time cannot select a session slot.
module attributes {udoncl.onnx_binding = {inputs = [{index = 0 : i32, name = "x"}], model_index = 0 : i32, outputs = []}} {
  func.func private @udononnxBindInput(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%session: !udonhl.ptr<0>, %name: !udonhl.ptr<0>, %c: i32) attributes {udoncl.export} {
    // expected-error @below {{udononnxBindInput requires a tensor name known at compile time}}
    %0 = func.call @udononnxBindInput(%session, %name, %session, %c, %session, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// A string the program may write is not a constant name.
module attributes {udoncl.onnx_binding = {inputs = [{index = 0 : i32, name = "x"}], model_index = 0 : i32, outputs = []}} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, initial_value = array<i8: 120, 0>, linkage = "internal", storage_type = !llvm.array<2 x i8>, sym_name = "name"}> : () -> ()
  func.func private @udononnxBindInput(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%session: !udonhl.ptr<0>, %c: i32) attributes {udoncl.export} {
    %name = udonhl.address_of @name : <0>
    // expected-error @below {{udononnxBindInput requires a tensor name known at compile time}}
    %0 = func.call @udononnxBindInput(%session, %name, %session, %c, %session, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// An unknown name lists the graph inputs.
module attributes {udoncl.onnx_binding = {inputs = [{index = 0 : i32, name = "x"}, {index = 1 : i32, name = "y"}], model_index = 0 : i32, outputs = []}} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 122, 0>, linkage = "internal", storage_type = !llvm.array<2 x i8>, sym_name = "name"}> : () -> ()
  func.func private @udononnxBindInput(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%session: !udonhl.ptr<0>, %c: i32) attributes {udoncl.export} {
    %name = udonhl.address_of @name : <0>
    // expected-error @below {{udononnxBindInput: the model has no graph input "z" (graph inputs: "x", "y")}}
    %0 = func.call @udononnxBindInput(%session, %name, %session, %c, %session, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// A graph input bound as an output says which bind it needs.
module attributes {udoncl.onnx_binding = {inputs = [{index = 0 : i32, name = "x"}], model_index = 0 : i32, outputs = [{index = 0 : i32, name = "y"}]}} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 120, 0>, linkage = "internal", storage_type = !llvm.array<2 x i8>, sym_name = "name"}> : () -> ()
  func.func private @udononnxBindOutput(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%session: !udonhl.ptr<0>, %c: i32) attributes {udoncl.export} {
    %name = udonhl.address_of @name : <0>
    // expected-error @below {{udononnxBindOutput: the model has no graph output "x"; it is a graph input, bound with udononnxBindInput}}
    %0 = func.call @udononnxBindOutput(%session, %name, %session, %c, %session, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// A name without its terminating NUL is not a string.
module attributes {udoncl.onnx_binding = {inputs = [{index = 0 : i32, name = "x"}], model_index = 0 : i32, outputs = []}} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 120>, linkage = "internal", storage_type = !llvm.array<1 x i8>, sym_name = "name"}> : () -> ()
  func.func private @udononnxBindInput(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%session: !udonhl.ptr<0>, %c: i32) attributes {udoncl.export} {
    %name = udonhl.address_of @name : <0>
    // expected-error @below {{udononnxBindInput requires a tensor name known at compile time}}
    %0 = func.call @udononnxBindInput(%session, %name, %session, %c, %session, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// A binding without its model index cannot name the model of a session.
// expected-error @below {{ONNX binding has no model index}}
module attributes {udoncl.onnx_binding = {inputs = [], outputs = []}} {
}

// -----

// A run names one session.
module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, outputs = []}} {
  func.func private @udononnxRun(!udonhl.ptr<0>, i32) -> i32
  func.func @Run(%session: !udonhl.ptr<0>, %c: i32) attributes {udoncl.export} {
    // expected-error @below {{udononnxRun requires (session)}}
    %0 = func.call @udononnxRun(%session, %c) : (!udonhl.ptr<0>, i32) -> i32
    return
  }
}
