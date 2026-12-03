// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-resolve-onnx-model-names %s

// A model name only known at run time would need a run-time lookup.
module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}} {
  func.func private @udononnxCreateSession(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>, %name: !udonhl.ptr<0>) attributes {udoncl.export} {
    // expected-error @below {{udononnxCreateSession requires a model name known at compile time (models: "unet")}}
    %0 = func.call @udononnxCreateSession(%context, %context, %name, %context) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// A string the program may write is not a constant name.
module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, initial_value = array<i8: 117, 110, 101, 116, 0>, linkage = "internal", storage_type = !llvm.array<5 x i8>, sym_name = "name"}> : () -> ()
  func.func private @udononnxCreateSession(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>) attributes {udoncl.export} {
    %name = udonhl.address_of @name : <0>
    // expected-error @below {{udononnxCreateSession requires a model name known at compile time (models: "unet")}}
    %0 = func.call @udononnxCreateSession(%context, %context, %name, %context) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// A name no model has lists the models.
module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 118, 97, 101, 0>, linkage = "internal", storage_type = !llvm.array<4 x i8>, sym_name = "vae"}> : () -> ()
  func.func private @udononnxCreateSession(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>) attributes {udoncl.export} {
    %name = udonhl.address_of @vae : <0>
    // expected-error @below {{udononnxCreateSession: the Host has no model "vae" (models: "unet")}}
    %0 = func.call @udononnxCreateSession(%context, %context, %name, %context) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// The model argument is required.
module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}} {
  func.func private @udononnxCreateSession(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>) attributes {udoncl.export} {
    // expected-error @below {{udononnxCreateSession requires (context, queue, model, session)}}
    %0 = func.call @udononnxCreateSession(%context, %context, %context) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// A name no model of a linked Host has lists every model.
module attributes {udoncl.onnx_bindings = [{inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}, {inputs = [], model_index = 1 : i32, model_name = "vae", outputs = []}]} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 99, 108, 105, 112, 0>, linkage = "internal", storage_type = !llvm.array<5 x i8>, sym_name = "clip"}> : () -> ()
  func.func private @udononnxCreateSession(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>) attributes {udoncl.export} {
    %name = udonhl.address_of @clip : <0>
    // expected-error @below {{udononnxCreateSession: the Host has no model "clip" (models: "unet", "vae")}}
    %0 = func.call @udononnxCreateSession(%context, %context, %name, %context) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// Linked bindings are indexed by their position.
// expected-error @below {{linked ONNX binding 1 does not name its model with model index 1}}
module attributes {udoncl.onnx_bindings = [{inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}, {inputs = [], model_index = 0 : i32, model_name = "vae", outputs = []}]} {
}

// -----

// A Host is of one model or of linked models.
// expected-error @below {{an ONNX Host has both udoncl.onnx_binding and udoncl.onnx_bindings}}
module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}, udoncl.onnx_bindings = [{inputs = [], model_index = 0 : i32, model_name = "unet", outputs = []}]} {
}
