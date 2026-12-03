// RUN: %vrc-opt --udoncl-infer-onnx-shapes %s | %FileCheck %s

// A 0 in the shape of a Reshape (allowzero 0) copies the input's extent at
// that position. While the input has no ranked type yet, that extent is
// unknown: the result stays unranked instead of taking 0 as the extent.

// CHECK-LABEL: func.func @unranked_input
// CHECK: "onnx.Reshape"(%{{.*}}, %{{.*}}) <{allowzero = 0 : si64}> : (tensor<*xf32>, tensor<4xi64>) -> tensor<*xf32>
func.func @unranked_input(%x: tensor<*xf32>) -> tensor<*xf32> {
  %shape = onnx.Constant dense<[0, 320, 8, 8]> : tensor<4xi64>
  %y = "onnx.Reshape"(%x, %shape) {allowzero = 0 : si64} : (tensor<*xf32>, tensor<4xi64>) -> tensor<*xf32>
  "onnx.Return"(%y) : (tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @ranked_input
// CHECK: "onnx.Reshape"(%{{.*}}, %{{.*}}) <{allowzero = 0 : si64}> : (tensor<2x32x640xf32>, tensor<4xi64>) -> tensor<2x320x8x8xf32>
func.func @ranked_input(%x: tensor<2x32x640xf32>) -> tensor<*xf32> {
  %shape = onnx.Constant dense<[0, 320, 8, 8]> : tensor<4xi64>
  %y = "onnx.Reshape"(%x, %shape) {allowzero = 0 : si64} : (tensor<2x32x640xf32>, tensor<4xi64>) -> tensor<*xf32>
  "onnx.Return"(%y) : (tensor<*xf32>) -> ()
}

// With allowzero 1 a 0 is an extent of 0.
// CHECK-LABEL: func.func @allow_zero
// CHECK: -> tensor<0x320xf32>
func.func @allow_zero(%x: tensor<*xf32>) -> tensor<*xf32> {
  %shape = onnx.Constant dense<[0, 320]> : tensor<2xi64>
  %y = "onnx.Reshape"(%x, %shape) {allowzero = 1 : si64} : (tensor<*xf32>, tensor<2xi64>) -> tensor<*xf32>
  "onnx.Return"(%y) : (tensor<*xf32>) -> ()
}
