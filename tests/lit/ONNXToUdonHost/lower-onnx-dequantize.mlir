// RUN: %vrc-opt --udoncl-lower-onnx-to-host %s | %FileCheck %s

// ONNX DequantizeLinear is UdonATen dequantize (ATen dequantize of a
// per-tensor or per-channel affine quantized tensor); its attributes go
// with it.

// CHECK: func.func private @__udon_onnx_dequantizelinear_0(tensor<4x3xi8>, tensor<4xf32>, tensor<4xi8>) -> tensor<4x3xf32>
// CHECK-SAME: udon.onnx.operation = "DequantizeLinear"
// CHECK-SAME: udon.onnx.provider = "udonatenDequantize"
// CHECK: udon.onnx.attributes = {axis = 0 : si64, udoncl.unsigned_values}
func.func @main_graph(%x: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %q = onnx.Constant dense<[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]> : tensor<4x3xi8>
  %scale = onnx.Constant dense<[0.5, 0.25, 0.125, 1.0]> : tensor<4xf32>
  %zero = onnx.Constant dense<[0, 1, 2, 3]> : tensor<4xi8>
  %w = "onnx.DequantizeLinear"(%q, %scale, %zero) {axis = 0 : si64, udoncl.unsigned_values}
      : (tensor<4x3xi8>, tensor<4xf32>, tensor<4xi8>) -> tensor<4x3xf32>
  %y = "onnx.Add"(%w, %x) : (tensor<4x3xf32>, tensor<4x3xf32>) -> tensor<4x3xf32>
  "onnx.Return"(%y) : (tensor<4x3xf32>) -> ()
}
