// RUN: %vrc-opt --udoncl-fold-onnx-reduce-mean-axes %s | %FileCheck %s

// Opset 18 ReduceMean takes its axes as an input; with constant axes it is
// the ReduceMean of opset 13 with an axes attribute. Empty or absent axes
// reduce every axis, unless noop_with_empty_axes makes it the identity.
// Axes computed at run time stay an input.

module {
  // CHECK-LABEL: func.func @constant_axes
  // CHECK: %[[Y:.*]] = "onnx.ReduceMeanV13"(%arg0) <{axes = [0, -1], keepdims = 0 : si64}> : (tensor<2x3x4xf32>) -> tensor<3xf32>
  // CHECK: onnx.Return %[[Y]]
  func.func @constant_axes(%x: tensor<2x3x4xf32>) -> tensor<3xf32> {
    %axes = onnx.Constant dense<[0, -1]> : tensor<2xi64>
    %y = "onnx.ReduceMean"(%x, %axes) {keepdims = 0 : si64, noop_with_empty_axes = 0 : si64}
        : (tensor<2x3x4xf32>, tensor<2xi64>) -> tensor<3xf32>
    onnx.Return %y : tensor<3xf32>
  }

  // CHECK-LABEL: func.func @absent_axes
  // CHECK: "onnx.ReduceMeanV13"(%arg0) <{keepdims = 1 : si64}> : (tensor<2x3xf32>) -> tensor<1x1xf32>
  func.func @absent_axes(%x: tensor<2x3xf32>) -> tensor<1x1xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %y = "onnx.ReduceMean"(%x, %none) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64}
        : (tensor<2x3xf32>, none) -> tensor<1x1xf32>
    onnx.Return %y : tensor<1x1xf32>
  }

  // CHECK-LABEL: func.func @empty_axes_noop
  // CHECK-NOT: onnx.ReduceMean
  // CHECK-NOT: onnx.Constant
  // CHECK: onnx.Return %arg0
  func.func @empty_axes_noop(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %axes = onnx.Constant dense<> : tensor<0xi64>
    %y = "onnx.ReduceMean"(%x, %axes) {keepdims = 1 : si64, noop_with_empty_axes = 1 : si64}
        : (tensor<2x3xf32>, tensor<0xi64>) -> tensor<2x3xf32>
    onnx.Return %y : tensor<2x3xf32>
  }

  // CHECK-LABEL: func.func @empty_axes_reduce_all
  // CHECK: "onnx.ReduceMeanV13"(%arg0) <{keepdims = 0 : si64}> : (tensor<2x3xf32>) -> tensor<f32>
  func.func @empty_axes_reduce_all(%x: tensor<2x3xf32>) -> tensor<f32> {
    %axes = onnx.Constant dense<> : tensor<0xi64>
    %y = "onnx.ReduceMean"(%x, %axes) {keepdims = 0 : si64, noop_with_empty_axes = 0 : si64}
        : (tensor<2x3xf32>, tensor<0xi64>) -> tensor<f32>
    onnx.Return %y : tensor<f32>
  }

  // CHECK-LABEL: func.func @runtime_axes
  // CHECK: "onnx.ReduceMean"(%arg0, %arg1)
  func.func @runtime_axes(%x: tensor<2x3xf32>, %axes: tensor<1xi64>) -> tensor<2x1xf32> {
    %y = "onnx.ReduceMean"(%x, %axes) {keepdims = 1 : si64, noop_with_empty_axes = 0 : si64}
        : (tensor<2x3xf32>, tensor<1xi64>) -> tensor<2x1xf32>
    onnx.Return %y : tensor<2x1xf32>
  }
}
