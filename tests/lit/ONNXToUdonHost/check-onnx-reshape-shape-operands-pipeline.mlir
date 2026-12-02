// RUN: not %vrc-opt --udoncl-check-onnx-reshape-shape-operands \
// RUN:   --shape-inference %s 2>&1 | %FileCheck %s

// Reshape of ranked data by the Shape of a graph input of unknown rank:
// ONNX-MLIR's shape inference crashed on it; the check stops the pipeline
// with a diagnostic first.

// CHECK: error: ONNX Reshape shape operand has no known length: it is the Shape of graph input 'y' of unknown rank
// CHECK-NOT: Stack dump
func.func @main_graph(%x: tensor<2x6xf32> {onnx.name = "x"},
                      %y: tensor<*xf32> {onnx.name = "y"}) -> tensor<*xf32> {
  %shape = "onnx.Shape"(%y) <{start = 0 : si64}>
      : (tensor<*xf32>) -> tensor<*xi64>
  %0 = "onnx.Reshape"(%x, %shape) <{allowzero = 0 : si64}>
      : (tensor<2x6xf32>, tensor<*xi64>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}
