// RUN: %vrc-opt --udoncl-decompose-onnx-conv-bias %s | %FileCheck %s

// ONNX Conv(X, W, B) adds B[m] to every element of output channel m. The
// UdonDNN convolution contract (cudnnConvolutionForward) takes no bias;
// PyTorch adds it after the convolution with ATen add of the bias reshaped
// to [M, 1, ..., 1]. The Conv loses its bias input and an Add of the bias
// as an [M, 1, ..., 1] tensor (one unit axis per spatial axis) follows it.

module {
  // CHECK-LABEL: func.func @constant_bias
  // CHECK-DAG: %[[B:.*]] = arith.constant dense<{{\[\[\[}}5.000000e-01]], {{\[\[}}-1.000000e+00]], {{\[\[}}2.000000e+00]]]> : tensor<3x1x1xf32>
  // CHECK-DAG: %[[NONE:.*]] = "onnx.NoValue"
  // CHECK: %[[C:.*]] = "onnx.Conv"(%arg0, %{{.*}}, %[[NONE]]) <{auto_pad = "NOTSET", group = 1 : si64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [2, 2]}> {onnx_node_name = "conv"} : (tensor<2x4x8x8xf32>, tensor<3x4x3x3xf32>, none) -> tensor<2x3x4x4xf32>
  // CHECK: %[[Y:.*]] = "onnx.Add"(%[[C]], %[[B]]) : (tensor<2x3x4x4xf32>, tensor<3x1x1xf32>) -> tensor<2x3x4x4xf32>
  // CHECK: onnx.Return %[[Y]]
  func.func @constant_bias(%x: tensor<2x4x8x8xf32>) -> tensor<2x3x4x4xf32> {
    %w = onnx.Constant dense<1.0> : tensor<3x4x3x3xf32>
    %b = onnx.Constant dense<[0.5, -1.0, 2.0]> : tensor<3xf32>
    %y = "onnx.Conv"(%x, %w, %b)
        <{auto_pad = "NOTSET", group = 1 : si64, kernel_shape = [3, 3],
          pads = [1, 1, 1, 1], strides = [2, 2]}> {onnx_node_name = "conv"}
        : (tensor<2x4x8x8xf32>, tensor<3x4x3x3xf32>, tensor<3xf32>)
        -> tensor<2x3x4x4xf32>
    onnx.Return %y : tensor<2x3x4x4xf32>
  }

  // A bias computed at run time is reshaped; a 1-D Conv has one unit axis.
  // CHECK-LABEL: func.func @input_bias_1d
  // CHECK: %[[C:.*]] = "onnx.Conv"(%arg0, %arg1, %{{.*}}) {{.*}} -> tensor<1x2x3xf32>
  // CHECK: %[[B:.*]] = "onnx.Reshape"(%arg2, %{{.*}}) <{allowzero = 0 : si64}> : (tensor<2xf32>, tensor<2xi64>) -> tensor<2x1xf32>
  // CHECK: "onnx.Add"(%[[C]], %[[B]]) : (tensor<1x2x3xf32>, tensor<2x1xf32>) -> tensor<1x2x3xf32>
  func.func @input_bias_1d(%x: tensor<1x4x5xf32>, %w: tensor<2x4x3xf32>,
                           %b: tensor<2xf32>) -> tensor<1x2x3xf32> {
    %y = "onnx.Conv"(%x, %w, %b) <{auto_pad = "NOTSET", group = 1 : si64}>
        : (tensor<1x4x5xf32>, tensor<2x4x3xf32>, tensor<2xf32>)
        -> tensor<1x2x3xf32>
    onnx.Return %y : tensor<1x2x3xf32>
  }

  // CHECK-LABEL: func.func @no_bias
  // CHECK: "onnx.Conv"
  // CHECK-NOT: onnx.Add
  func.func @no_bias(%x: tensor<1x4x5xf32>, %w: tensor<2x4x3xf32>)
      -> tensor<1x2x3xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %y = "onnx.Conv"(%x, %w, %none) <{auto_pad = "NOTSET", group = 1 : si64}>
        : (tensor<1x4x5xf32>, tensor<2x4x3xf32>, none) -> tensor<1x2x3xf32>
    onnx.Return %y : tensor<1x2x3xf32>
  }
}
