// RUN: %vrc-opt --udoncl-upgrade-onnx-resize --udoncl-infer-onnx-shapes \
// RUN:   --shape-inference --simplify-shape-related-ops-onnx \
// RUN:   --constprop-onnx --canonicalize %s | %FileCheck %s

// A group normalization decomposition behind a Resize of opset 13 (the
// frontend's shape pipeline). ONNX-MLIR types no ResizeV13, so the Shape of
// its result stayed unranked, and its shape inference of the restoring
// Reshape(ranked data, unranked shape) crashed. Upgraded to the opset 19
// Resize, every result is typed and the Shape folds to a constant.

// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: -> tensor<1x8x8x8xf32>
// CHECK: "onnx.Resize"({{.*}}) -> tensor<1x8x8x8xf32>
// CHECK-NOT: onnx.Shape
// CHECK: "onnx.Reshape"({{.*}}) -> tensor<1x8x8x8xf32>
func.func @main_graph(%x: tensor<1x8x4x4xf32>, %gamma: tensor<8x1x1xf32>,
                      %beta: tensor<8x1x1xf32>) -> tensor<*xf32> {
  %scales = onnx.Constant dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>
  %groups = onnx.Constant dense<[0, 2, -1]> : tensor<3xi64>
  %ones = onnx.Constant dense<1.0> : tensor<2xf32>
  %zeros = onnx.Constant dense<0.0> : tensor<2xf32>
  %none = "onnx.NoValue"() {value} : () -> none
  %resized = "onnx.ResizeV13"(%x, %none, %scales, %none)
      <{coordinate_transformation_mode = "asymmetric",
        cubic_coeff_a = -7.500000e-01 : f32, exclude_outside = 0 : si64,
        extrapolation_value = 0.000000e+00 : f32, mode = "nearest",
        nearest_mode = "floor"}>
      : (tensor<1x8x4x4xf32>, none, tensor<4xf32>, none) -> tensor<*xf32>
  %grouped = "onnx.Reshape"(%resized, %groups) <{allowzero = 0 : si64}>
      : (tensor<*xf32>, tensor<3xi64>) -> tensor<*xf32>
  %normalized = "onnx.InstanceNormalization"(%grouped, %ones, %zeros)
      <{epsilon = 9.99999997E-7 : f32}>
      : (tensor<*xf32>, tensor<2xf32>, tensor<2xf32>) -> tensor<*xf32>
  %shape = "onnx.Shape"(%resized) <{start = 0 : si64}>
      : (tensor<*xf32>) -> tensor<*xi64>
  %restored = "onnx.Reshape"(%normalized, %shape) <{allowzero = 0 : si64}>
      : (tensor<*xf32>, tensor<*xi64>) -> tensor<*xf32>
  %scaled = "onnx.Mul"(%restored, %gamma)
      : (tensor<*xf32>, tensor<8x1x1xf32>) -> tensor<*xf32>
  %shifted = "onnx.Add"(%scaled, %beta)
      : (tensor<*xf32>, tensor<8x1x1xf32>) -> tensor<*xf32>
  onnx.Return %shifted : tensor<*xf32>
}
