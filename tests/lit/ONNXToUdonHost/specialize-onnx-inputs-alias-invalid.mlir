// RUN: not %vrc-opt %s "--udoncl-specialize-onnx-inputs=dimensions=batch=1 dimension-bounds=past=511 dimension-aliases=total=unknown+1" 2>&1 | %FileCheck %s --check-prefix=TARGET
// RUN: not %vrc-opt %s "--udoncl-specialize-onnx-inputs=dimensions=batch=1 dimension-bounds=past=511 dimension-aliases=past=batch+1" 2>&1 | %FileCheck %s --check-prefix=NAMED
// RUN: not %vrc-opt %s "--udoncl-specialize-onnx-inputs=dimensions=batch=1 dimension-bounds=past=511 dimension-aliases=total=past+1;other=past" 2>&1 | %FileCheck %s --check-prefix=UNUSED
// RUN: not %vrc-opt %s "--udoncl-specialize-onnx-inputs=dimensions=batch=1 dimension-bounds=past=511 dimension-aliases=total=past-1" 2>&1 | %FileCheck %s --check-prefix=SYNTAX

// An alias names a dimension that is neither fixed nor bounded itself as a
// fixed or bounded dimension plus a non-negative offset, and is used.

module {
  func.func @main_graph(
      %mask: tensor<?x?xi64> {onnx.dim_params = "0:batch,1:total", onnx.name = "attention_mask"},
      %past: tensor<?x4x?x64xf32> {onnx.dim_params = "0:batch,2:past", onnx.name = "past_key"}) {
    return
  }
}

// TARGET: error: ONNX dimension alias 'total' names 'unknown', which is neither fixed (DIMENSIONS) nor bounded (DIMENSION_BOUNDS)
// NAMED: error: ONNX dimension 'past' is both an alias and fixed or bounded
// UNUSED: error: ONNX dimension alias 'other' is not a dimension of any model input or output
// SYNTAX: error: invalid ONNX input specialization bindings
