// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-link-onnx-hosts %s

// Only ONNX Hosts link: every nested module names its model.
module {
  // expected-error @+1 {{an ONNX Host to link has no ONNX binding metadata with a model name}}
  module {
  }
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "b", outputs = []}} {
  }
}

// -----

// Operations beside the ONNX Hosts do not link.
// expected-error @+1 {{ONNX Hosts link only from nested modules}}
module {
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "a", outputs = []}} {
  }
  func.func private @clFlush(!udonhl.ptr<0>) -> i32
}

// -----

// Two models of one name could not be told apart.
module {
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "a", outputs = []}} {
  }
  // expected-error @+1 {{two ONNX models are named "a"}}
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "a", outputs = []}} {
  }
}

// -----

// The external declarations of two models must agree.
module {
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "a", outputs = []}} {
    func.func private @clFlush(!udonhl.ptr<0>) -> i32
  }
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "b", outputs = []}} {
    // expected-error @+1 {{ONNX Hosts declare @clFlush differently}}
    func.func private @clFlush(i32) -> i32
  }
}

// -----

// A module attribute the link does not know how to combine is an error.
module {
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "a", outputs = []}} {
  }
  // expected-error @+1 {{ONNX Hosts do not link the module attribute udoncl.mystery}}
  module attributes {udoncl.mystery, udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "b", outputs = []}} {
  }
}

// -----

// Models lowered differently do not link.
module {
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "a", outputs = []}, udoncl.onnx_lowering = "library-calls-v2"} {
  }
  // expected-error @+1 {{ONNX Hosts lowered as "library-calls-v1" and "library-calls-v2" do not link}}
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "b", outputs = []}, udoncl.onnx_lowering = "library-calls-v1"} {
  }
}

// -----

// A static tensor id must be known at compile time to move it.
module {
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "a", outputs = []}, udoncl.static_tensors = [{id = 0 : i32}]} {
  }
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "b", outputs = []}, udoncl.static_tensors = [{id = 0 : i32}]} {
    func.func private @__vrc_opencl_static_tensor(i32, i32) -> i32
    func.func @udononnxGeneratedRun(%graph: i32, %id: i32) -> i32 {
      // expected-error @+1 {{the static tensor id of an ONNX Host is not a constant}}
      %0 = call @__vrc_opencl_static_tensor(%id, %id) : (i32, i32) -> i32
      return %0 : i32
    }
  }
}

// -----

// Every model supplies the same generated dispatchers.
module {
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "a", outputs = []}} {
    func.func @udononnxGeneratedDispose(%graph: i32) -> i32 {
      return %graph : i32
    }
  }
  // expected-error @+1 {{ONNX model "b" has no udononnxGeneratedDispose}}
  module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "b", outputs = []}} {
  }
}
