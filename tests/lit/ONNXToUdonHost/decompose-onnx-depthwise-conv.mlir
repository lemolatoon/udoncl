// RUN: %vrc-opt --udoncl-decompose-onnx-depthwise-conv %s | %FileCheck %s

// A depthwise 1-D Conv (group == input channels == output channels, one
// input channel per group, no pads, unit strides and dilations) with a
// constant weight W[C, 1, K] is, for every output position t,
// Y[n, c, t] = sum over k of X[n, c, t + k] * W[c, 0, k]: K Slices of X,
// each scaled by its weight column W[:, 0, k] as a [C, 1] constant, summed
// in ascending k, plus the bias as a [C, 1] term.

module {
  func.func @depthwise(%input: tensor<1x4x5xf32>) -> (tensor<1x4x3xf32>, tensor<1x4x3xf32>) {
    %weight = onnx.Constant dense<[[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]],
                                   [[7.0, 8.0, 9.0]], [[10.0, 11.0, 12.0]]]>
        : tensor<4x1x3xf32>
    %bias = onnx.Constant dense<[0.5, 1.5, 2.5, 3.5]> : tensor<4xf32>
    %none = "onnx.NoValue"() {value} : () -> none
    %plain = "onnx.Conv"(%input, %weight, %none)
        <{auto_pad = "NOTSET", group = 4 : si64, kernel_shape = [3]}>
        : (tensor<1x4x5xf32>, tensor<4x1x3xf32>, none) -> tensor<1x4x3xf32>
    %biased = "onnx.Conv"(%input, %weight, %bias)
        <{auto_pad = "NOTSET", dilations = [1], group = 4 : si64,
          kernel_shape = [3], pads = [0, 0], strides = [1]}>
        : (tensor<1x4x5xf32>, tensor<4x1x3xf32>, tensor<4xf32>) -> tensor<1x4x3xf32>
    "onnx.Return"(%plain, %biased) : (tensor<1x4x3xf32>, tensor<1x4x3xf32>) -> ()
  }

// CHECK-LABEL: func.func @depthwise
// CHECK-SAME: (%[[X:.*]]: tensor<1x4x5xf32>)
// CHECK-DAG: %[[W0:.*]] = arith.constant dense<{{\[\[}}1.000000e+00], [4.000000e+00], [7.000000e+00], [1.000000e+01]]> : tensor<4x1xf32>
// CHECK-DAG: %[[W1:.*]] = arith.constant dense<{{\[\[}}2.000000e+00], [5.000000e+00], [8.000000e+00], [1.100000e+01]]> : tensor<4x1xf32>
// CHECK-DAG: %[[W2:.*]] = arith.constant dense<{{\[\[}}3.000000e+00], [6.000000e+00], [9.000000e+00], [1.200000e+01]]> : tensor<4x1xf32>
// CHECK-DAG: %[[B:.*]] = arith.constant dense<{{\[\[}}5.000000e-01], [1.500000e+00], [2.500000e+00], [3.500000e+00]]> : tensor<4x1xf32>
// CHECK: %[[S0:.*]] = "onnx.Slice"(%[[X]], {{.*}}) : {{.*}} -> tensor<1x4x3xf32>
// CHECK: %[[P0:.*]] = "onnx.Mul"(%[[S0]], %[[W0]])
// CHECK: %[[S1:.*]] = "onnx.Slice"(%[[X]], {{.*}}) : {{.*}} -> tensor<1x4x3xf32>
// CHECK: %[[P1:.*]] = "onnx.Mul"(%[[S1]], %[[W1]])
// CHECK: %[[A1:.*]] = "onnx.Add"(%[[P0]], %[[P1]])
// CHECK: %[[S2:.*]] = "onnx.Slice"(%[[X]], {{.*}}) : {{.*}} -> tensor<1x4x3xf32>
// CHECK: %[[P2:.*]] = "onnx.Mul"(%[[S2]], %[[W2]])
// CHECK: %[[Y:.*]] = "onnx.Add"(%[[A1]], %[[P2]])
// CHECK: %[[Z:.*]] = "onnx.Add"(%{{.*}}, %[[B]]) : (tensor<1x4x3xf32>, tensor<4x1xf32>) -> tensor<1x4x3xf32>
// CHECK-NOT: onnx.Conv
// CHECK: onnx.Return %[[Y]], %[[Z]]

  // Grouped (not depthwise), padded, strided and dynamic-weight
  // convolutions are kept.
  func.func @kept(%input: tensor<1x4x5xf32>, %dynamic: tensor<4x1x3xf32>,
                  %pair: tensor<4x2x3xf32>)
      -> (tensor<1x4x5xf32>, tensor<1x4x2xf32>, tensor<1x4x3xf32>, tensor<1x4x3xf32>) {
    %weight = onnx.Constant dense<1.0> : tensor<4x1x3xf32>
    %none = "onnx.NoValue"() {value} : () -> none
    %padded = "onnx.Conv"(%input, %weight, %none)
        <{auto_pad = "NOTSET", group = 4 : si64, kernel_shape = [3], pads = [1, 1]}>
        : (tensor<1x4x5xf32>, tensor<4x1x3xf32>, none) -> tensor<1x4x5xf32>
    %strided = "onnx.Conv"(%input, %weight, %none)
        <{auto_pad = "NOTSET", group = 4 : si64, kernel_shape = [3], strides = [2]}>
        : (tensor<1x4x5xf32>, tensor<4x1x3xf32>, none) -> tensor<1x4x2xf32>
    %runtime = "onnx.Conv"(%input, %dynamic, %none)
        <{auto_pad = "NOTSET", group = 4 : si64, kernel_shape = [3]}>
        : (tensor<1x4x5xf32>, tensor<4x1x3xf32>, none) -> tensor<1x4x3xf32>
    %grouped = "onnx.Conv"(%input, %pair, %none)
        <{auto_pad = "NOTSET", group = 2 : si64, kernel_shape = [3]}>
        : (tensor<1x4x5xf32>, tensor<4x2x3xf32>, none) -> tensor<1x4x3xf32>
    "onnx.Return"(%padded, %strided, %runtime, %grouped)
        : (tensor<1x4x5xf32>, tensor<1x4x2xf32>, tensor<1x4x3xf32>, tensor<1x4x3xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @kept
// CHECK-COUNT-4: "onnx.Conv"
