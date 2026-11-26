// RUN: %vrc-opt --udoncl-infer-onnx-shapes %s | %FileCheck %s

// Split with constant sizes gives every result its slice of the axis; Conv
// follows the ONNX output size formula with explicit pads, strides and
// dilations. Both propagate shapes behind an unranked producer, such as the
// short convolution of an LFM2 layer behind a contrib operator.

module {
  func.func @main_graph(%input: tensor<1x12x1xf32>, %state: tensor<1x4x3xf32>,
                        %weight: tensor<4x1x3xf32>, %image: tensor<1x2x9x9xf32>,
                        %kernel: tensor<3x2x3x3xf32>)
      -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
    %sizes = onnx.Constant dense<[4, 4, 4]> : tensor<3xi64>
    %none = "onnx.NoValue"() {value} : () -> none
    %parts:3 = "onnx.Split"(%input, %sizes) <{axis = 1 : si64}>
        : (tensor<1x12x1xf32>, tensor<3xi64>)
        -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>)
    %gated = "onnx.Mul"(%parts#0, %parts#2)
        : (tensor<*xf32>, tensor<*xf32>) -> tensor<*xf32>
    %window = "onnx.Concat"(%state, %gated) <{axis = 2 : si64}>
        : (tensor<1x4x3xf32>, tensor<*xf32>) -> tensor<*xf32>
    %convolved = "onnx.Conv"(%window, %weight, %none)
        <{auto_pad = "NOTSET", group = 4 : si64, kernel_shape = [3]}>
        : (tensor<*xf32>, tensor<4x1x3xf32>, none) -> tensor<*xf32>
    %strided = "onnx.Conv"(%image, %kernel, %none)
        <{auto_pad = "NOTSET", dilations = [2, 1], group = 1 : si64,
          kernel_shape = [3, 3], pads = [1, 0, 1, 0], strides = [2, 3]}>
        : (tensor<1x2x9x9xf32>, tensor<3x2x3x3xf32>, none) -> tensor<*xf32>
    "onnx.Return"(%convolved, %parts#1, %strided)
        : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @main_graph({{.*}}) -> (tensor<1x4x2xf32>, tensor<1x4x1xf32>, tensor<1x3x4x3xf32>)
// CHECK: "onnx.Split"({{.*}}) -> (tensor<1x4x1xf32>, tensor<1x4x1xf32>, tensor<1x4x1xf32>)
// CHECK: "onnx.Concat"({{.*}}) -> tensor<1x4x4xf32>
// CHECK: "onnx.Conv"({{.*}}) -> tensor<1x4x2xf32>
// CHECK: "onnx.Conv"({{.*}}) -> tensor<1x3x4x3xf32>
