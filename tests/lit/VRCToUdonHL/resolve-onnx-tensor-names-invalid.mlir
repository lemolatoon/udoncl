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

// -----

// In a Host of several models a session must come from the variable it was
// created into.
module attributes {udoncl.onnx_bindings = [{inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}, {inputs = [], model_index = 1 : i32, model_name = "vae", outputs = []}]} {
  func.func private @udononnxRun(!udonhl.ptr<0>) -> i32
  func.func @Run(%session: !udonhl.ptr<0>) attributes {udoncl.export} {
    // expected-error @below {{udononnxRun: the model of the session is not known at compile time (models: "unet", "vae"); load the session from the variable udononnxCreateSession created it into}}
    %0 = func.call @udononnxRun(%session) : (!udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// The sessions of two models in one variable cannot be told apart.
module attributes {udoncl.onnx_bindings = [{inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}, {inputs = [], model_index = 1 : i32, model_name = "vae", outputs = []}]} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "session"}> : () -> ()
  func.func private @udononnxCreateSessionAt(!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
  func.func private @udononnxRun(!udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>) attributes {udoncl.export} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cell = udonhl.address_of @session : <0>
    %0 = func.call @udononnxCreateSessionAt(%context, %context, %c0, %cell) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
    // expected-error @below {{the sessions of two ONNX models are created into one variable; keep the session of each model in its own variable}}
    %1 = func.call @udononnxCreateSessionAt(%context, %context, %c1, %cell) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
    %session = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %2 = func.call @udononnxRun(%session) : (!udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// A session created through a pointer the compiler cannot follow has no
// variable.
module attributes {udoncl.onnx_bindings = [{inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}, {inputs = [], model_index = 1 : i32, model_name = "vae", outputs = []}]} {
  func.func private @udononnxCreateSessionAt(!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
  func.func private @udononnxRun(!udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>, %out: !udonhl.ptr<0>) attributes {udoncl.export} {
    %c0 = arith.constant 0 : i32
    // expected-error @below {{udononnxCreateSession of a Host of several models must create its session into one variable known at compile time}}
    %0 = func.call @udononnxCreateSessionAt(%context, %context, %c0, %out) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
    %1 = func.call @udononnxRun(%context) : (!udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// An unknown tensor of a linked model names the model.
module attributes {udoncl.onnx_bindings = [{inputs = [{index = 0 : i32, name = "sample"}], model_index = 0 : i32, model_name = "unet", outputs = []}, {inputs = [{index = 0 : i32, name = "latent"}], model_index = 1 : i32, model_name = "vae", outputs = []}]} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 115, 97, 109, 112, 108, 101, 0>, linkage = "internal", storage_type = !llvm.array<7 x i8>, sym_name = "sample"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "vae_session"}> : () -> ()
  func.func private @udononnxCreateSessionAt(!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
  func.func private @udononnxBindInput(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>, %c: i32) attributes {udoncl.export} {
    %c1 = arith.constant 1 : i32
    %cell = udonhl.address_of @vae_session : <0>
    %0 = func.call @udononnxCreateSessionAt(%context, %context, %c1, %cell) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
    %vae = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %name = udonhl.address_of @sample : <0>
    // expected-error @below {{udononnxBindInput: the model "vae" has no graph input "sample" (graph inputs: "latent")}}
    %1 = func.call @udononnxBindInput(%vae, %name, %context, %c, %context, %context) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}
