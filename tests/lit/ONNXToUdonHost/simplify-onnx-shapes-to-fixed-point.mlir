// RUN: %vrc-opt --udoncl-simplify-onnx-shapes-to-fixed-point %s | %FileCheck %s
// RUN: not %vrc-opt --udoncl-simplify-onnx-shapes-to-fixed-point=max-rounds=1 \
// RUN:   %s 2>&1 | %FileCheck %s --check-prefix=CAP

// ONNX-MLIR's simplify-shape-related-ops-onnx alternates shape
// simplification, constant propagation and shape inference three times, so a
// chain of Reshape(x, Shape(x)) behind values typed only by an earlier link
// keeps unknown extents past its third link. The pass repeats shape
// inference, Gather index normalization, shape simplification and constant
// propagation until the module no longer changes, and reports a module that
// still changes after max-rounds rounds.

// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: -> tensor<2x6xf32>
// CHECK-NOT: onnx.Shape
// CHECK-NOT: tensor<*x
// CHECK-NOT: ?x
// CAP: error: ONNX shape simplification did not reach a fixed point within 1 round
func.func @main_graph(%x: tensor<2x6xf32>) -> tensor<*xf32> {
  %r0 = "onnx.Relu"(%x) : (tensor<2x6xf32>) -> tensor<*xf32>
  %s0 = "onnx.Shape"(%r0) <{start = 0 : si64}>
      : (tensor<*xf32>) -> tensor<*xi64>
  %y0 = "onnx.Reshape"(%r0, %s0) <{allowzero = 0 : si64}>
      : (tensor<*xf32>, tensor<*xi64>) -> tensor<*xf32>
  %r1 = "onnx.Relu"(%y0) : (tensor<*xf32>) -> tensor<*xf32>
  %s1 = "onnx.Shape"(%r1) <{start = 0 : si64}>
      : (tensor<*xf32>) -> tensor<*xi64>
  %y1 = "onnx.Reshape"(%r1, %s1) <{allowzero = 0 : si64}>
      : (tensor<*xf32>, tensor<*xi64>) -> tensor<*xf32>
  %r2 = "onnx.Relu"(%y1) : (tensor<*xf32>) -> tensor<*xf32>
  %s2 = "onnx.Shape"(%r2) <{start = 0 : si64}>
      : (tensor<*xf32>) -> tensor<*xi64>
  %y2 = "onnx.Reshape"(%r2, %s2) <{allowzero = 0 : si64}>
      : (tensor<*xf32>, tensor<*xi64>) -> tensor<*xf32>
  %r3 = "onnx.Relu"(%y2) : (tensor<*xf32>) -> tensor<*xf32>
  %s3 = "onnx.Shape"(%r3) <{start = 0 : si64}>
      : (tensor<*xf32>) -> tensor<*xi64>
  %y3 = "onnx.Reshape"(%r3, %s3) <{allowzero = 0 : si64}>
      : (tensor<*xf32>, tensor<*xi64>) -> tensor<*xf32>
  %r4 = "onnx.Relu"(%y3) : (tensor<*xf32>) -> tensor<*xf32>
  %s4 = "onnx.Shape"(%r4) <{start = 0 : si64}>
      : (tensor<*xf32>) -> tensor<*xi64>
  %y4 = "onnx.Reshape"(%r4, %s4) <{allowzero = 0 : si64}>
      : (tensor<*xf32>, tensor<*xi64>) -> tensor<*xf32>
  %r5 = "onnx.Relu"(%y4) : (tensor<*xf32>) -> tensor<*xf32>
  %s5 = "onnx.Shape"(%r5) <{start = 0 : si64}>
      : (tensor<*xf32>) -> tensor<*xi64>
  %y5 = "onnx.Reshape"(%r5, %s5) <{allowzero = 0 : si64}>
      : (tensor<*xf32>, tensor<*xi64>) -> tensor<*xf32>
  %out = "onnx.Relu"(%y5) : (tensor<*xf32>) -> tensor<*xf32>
  onnx.Return %out : tensor<*xf32>
}
