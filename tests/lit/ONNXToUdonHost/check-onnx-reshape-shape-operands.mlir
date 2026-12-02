// RUN: %vrc-opt --split-input-file --verify-diagnostics \
// RUN:   --udoncl-check-onnx-reshape-shape-operands %s

// The output rank of Reshape is the length of its 1-D shape operand.
// ONNX-MLIR's Reshape shape inference reads that length without checking
// it is known and crashes when it is not, so a shape operand whose length
// can never be known (a graph input of unknown length, or the Shape of a
// graph input of unknown rank) is rejected before shape inference.

func.func @main_graph(%data: tensor<2x6xf32>,
                      %other: tensor<*xf32> {onnx.name = "other"})
    -> tensor<*xf32> {
  %shape = "onnx.Shape"(%other) <{start = 0 : si64}>
      : (tensor<*xf32>) -> tensor<*xi64>
  // expected-error @below {{ONNX Reshape shape operand has no known length: it is the Shape of graph input 'other' of unknown rank}}
  %0 = "onnx.Reshape"(%data, %shape) <{allowzero = 0 : si64}>
      : (tensor<2x6xf32>, tensor<*xi64>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}

// -----

func.func @main_graph(%data: tensor<2x6xf32>,
                      %shape: tensor<?xi64> {onnx.name = "shape"})
    -> tensor<*xf32> {
  // expected-error @below {{ONNX Reshape shape operand has no known length: it is graph input 'shape' of type 'tensor<?xi64>'}}
  %0 = "onnx.Reshape"(%data, %shape) <{allowzero = 0 : si64}>
      : (tensor<2x6xf32>, tensor<?xi64>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}

// -----

// The Shape of a ranked graph input, a shape input of static length, and
// the Shape of a value shape inference may still type are accepted.
func.func @main_graph(%data: tensor<2x6xf32>, %ranked: tensor<?x3xf32>,
                      %shape: tensor<2xi64>, %x: tensor<1x4x2x2xf32>)
    -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %ranked_shape = "onnx.Shape"(%ranked) <{start = 0 : si64}>
      : (tensor<?x3xf32>) -> tensor<*xi64>
  %0 = "onnx.Reshape"(%data, %ranked_shape) <{allowzero = 0 : si64}>
      : (tensor<2x6xf32>, tensor<*xi64>) -> tensor<*xf32>
  %1 = "onnx.Reshape"(%data, %shape) <{allowzero = 0 : si64}>
      : (tensor<2x6xf32>, tensor<2xi64>) -> tensor<*xf32>
  %relu = "onnx.Relu"(%x) : (tensor<1x4x2x2xf32>) -> tensor<*xf32>
  %relu_shape = "onnx.Shape"(%relu) <{start = 0 : si64}>
      : (tensor<*xf32>) -> tensor<*xi64>
  %2 = "onnx.Reshape"(%x, %relu_shape) <{allowzero = 0 : si64}>
      : (tensor<1x4x2x2xf32>, tensor<*xi64>) -> tensor<*xf32>
  onnx.Return %0, %1, %2 : tensor<*xf32>, tensor<*xf32>, tensor<*xf32>
}
