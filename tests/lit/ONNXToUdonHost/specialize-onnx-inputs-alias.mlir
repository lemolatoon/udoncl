// RUN: %vrc-opt %s --split-input-file "--udoncl-specialize-onnx-inputs=dimensions=batch=1 dimension-bounds=past=511 dimension-aliases=total=past+1" | %FileCheck %s

// A dimension alias names one model dimension as an expression of another:
// total_sequence_length = past_sequence_length + 1 ties the attention mask
// and the presents of a decoder to its past. Every input and output that
// uses the alias gets the expression, so the mask is bounded like the past
// and a present is the in-place Concat extent past + 1.

module {
  func.func @main_graph(
      %mask: tensor<?x?xi64> {onnx.dim_params = "0:batch,1:total", onnx.name = "attention_mask"},
      %past: tensor<1x4x?x64xf32> {onnx.dim_params = "0:batch,2:past", onnx.name = "past_key"})
      -> (tensor<1x4x?x64xf32> {onnx.dim_params = "0:batch,2:total", onnx.name = "present_key"}) {
    return %past : tensor<1x4x?x64xf32>
  }
}

// CHECK: module attributes {udoncl.dimension_bounds = {past = 511 : i64}}
// CHECK: func.func @main_graph(%arg0: tensor<1x?xi64> {onnx.dim_params = "0:batch,1:past + 1", onnx.name = "attention_mask", udoncl.dim_exprs = [{axis = 1 : i64, offset = 1 : i64, symbol = "past"}]}, %arg1: tensor<1x4x?x64xf32> {{{.*}}udoncl.dim_exprs = [{axis = 2 : i64, offset = 0 : i64, symbol = "past"}]})
// CHECK-SAME: onnx.dim_params = "0:batch,2:past + 1", onnx.name = "present_key"

// -----

// An expression of the alias adds its own offset to the alias offset.

module {
  func.func @main_graph(
      %mask: tensor<?x?xi64> {onnx.dim_params = "0:batch,1:total + 2", onnx.name = "attention_mask"},
      %past: tensor<?x4x?x64xf32> {onnx.dim_params = "0:batch,2:past", onnx.name = "past_key"}) {
    return
  }
}

// CHECK: func.func @main_graph(%arg0: tensor<1x?xi64> {onnx.dim_params = "0:batch,1:past + 3", onnx.name = "attention_mask", udoncl.dim_exprs = [{axis = 1 : i64, offset = 3 : i64, symbol = "past"}]}
