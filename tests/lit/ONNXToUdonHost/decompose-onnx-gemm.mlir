// RUN: %vrc-opt --udoncl-decompose-onnx-gemm %s | %FileCheck %s

// ONNX Gemm(A, B, C) is alpha * op(A) op(B) + beta * C, with C broadcast
// unidirectionally to [M, N]. It becomes the ONNX MatMul of op(A) and
// op(B) (a transpose of a constant is folded, a run-time one is an ONNX
// Transpose), a Mul by alpha when alpha is not 1, and an Add of C (times
// beta when beta is not 1), so the product has every MatMul path and the
// bias is an UdonATen Add.

module {
  // A Linear layer: transB = 1 with a 1-D bias, alpha = beta = 1.
  // CHECK-LABEL: func.func @linear
  // CHECK-DAG: %[[W:.*]] = arith.constant dense<{{\[\[}}1.000000e+00, 3.000000e+00], [2.000000e+00, 4.000000e+00]]> : tensor<2x2xf32>
  // CHECK: %[[P:.*]] = "onnx.MatMul"(%arg0, %[[W]]) : (tensor<3x2xf32>, tensor<2x2xf32>) -> tensor<3x2xf32>
  // CHECK: %[[Y:.*]] = "onnx.Add"(%[[P]], %{{.*}}) : (tensor<3x2xf32>, tensor<2xf32>) -> tensor<3x2xf32>
  // CHECK-NOT: onnx.Gemm
  // CHECK: onnx.Return %[[Y]]
  func.func @linear(%x: tensor<3x2xf32>) -> tensor<3x2xf32> {
    %w = onnx.Constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>
    %b = onnx.Constant dense<[0.5, -1.0]> : tensor<2xf32>
    %y = "onnx.Gemm"(%x, %w, %b) {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : si64, transB = 1 : si64}
        : (tensor<3x2xf32>, tensor<2x2xf32>, tensor<2xf32>) -> tensor<3x2xf32>
    onnx.Return %y : tensor<3x2xf32>
  }

  // A run-time transposed A, alpha, and a constant C scaled by beta.
  // CHECK-LABEL: func.func @scaled
  // CHECK-DAG: %[[C:.*]] = arith.constant dense<[1.000000e+00, -2.000000e+00]> : tensor<2xf32>
  // CHECK-DAG: %[[ALPHA:.*]] = arith.constant dense<5.000000e-01> : tensor<1xf32>
  // CHECK: %[[A:.*]] = "onnx.Transpose"(%arg0) <{perm = [1, 0]}> : (tensor<4x3xf32>) -> tensor<3x4xf32>
  // CHECK: %[[P:.*]] = "onnx.MatMul"(%[[A]], %arg1) : (tensor<3x4xf32>, tensor<4x2xf32>) -> tensor<3x2xf32>
  // CHECK: %[[S:.*]] = "onnx.Mul"(%[[P]], %[[ALPHA]]) : (tensor<3x2xf32>, tensor<1xf32>) -> tensor<3x2xf32>
  // CHECK: %[[Y:.*]] = "onnx.Add"(%[[S]], %[[C]]) : (tensor<3x2xf32>, tensor<2xf32>) -> tensor<3x2xf32>
  // CHECK: onnx.Return %[[Y]]
  func.func @scaled(%a: tensor<4x3xf32>, %b: tensor<4x2xf32>) -> tensor<3x2xf32> {
    %c = onnx.Constant dense<[0.5, -1.0]> : tensor<2xf32>
    %y = "onnx.Gemm"(%a, %b, %c) {alpha = 0.5 : f32, beta = 2.0 : f32, transA = 1 : si64, transB = 0 : si64}
        : (tensor<4x3xf32>, tensor<4x2xf32>, tensor<2xf32>) -> tensor<3x2xf32>
    onnx.Return %y : tensor<3x2xf32>
  }

  // A run-time C scaled by beta, and no transposes: only the MatMul and
  // the bias remain.
  // CHECK-LABEL: func.func @runtime_bias
  // CHECK: %[[P:.*]] = "onnx.MatMul"(%arg0, %arg1)
  // CHECK: %[[C:.*]] = "onnx.Mul"(%arg2, %{{.*}}) : (tensor<3x1xf32>, tensor<1xf32>) -> tensor<3x1xf32>
  // CHECK: "onnx.Add"(%[[P]], %[[C]]) : (tensor<3x2xf32>, tensor<3x1xf32>) -> tensor<3x2xf32>
  func.func @runtime_bias(%a: tensor<3x4xf32>, %b: tensor<4x2xf32>, %c: tensor<3x1xf32>) -> tensor<3x2xf32> {
    %y = "onnx.Gemm"(%a, %b, %c) {alpha = 1.0 : f32, beta = -1.0 : f32, transA = 0 : si64, transB = 0 : si64}
        : (tensor<3x4xf32>, tensor<4x2xf32>, tensor<3x1xf32>) -> tensor<3x2xf32>
    onnx.Return %y : tensor<3x2xf32>
  }

  // No C: the product alone.
  // CHECK-LABEL: func.func @no_bias
  // CHECK: %[[P:.*]] = "onnx.MatMul"(%arg0, %arg1)
  // CHECK-NEXT: onnx.Return %[[P]]
  func.func @no_bias(%a: tensor<3x4xf32>, %b: tensor<4x2xf32>) -> tensor<3x2xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %y = "onnx.Gemm"(%a, %b, %none) {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : si64, transB = 0 : si64}
        : (tensor<3x4xf32>, tensor<4x2xf32>, none) -> tensor<3x2xf32>
    onnx.Return %y : tensor<3x2xf32>
  }
}
