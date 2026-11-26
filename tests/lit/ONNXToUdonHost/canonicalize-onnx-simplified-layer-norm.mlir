// RUN: %vrc-opt --udoncl-canonicalize-onnx-library-patterns %s | %FileCheck %s

// ONNX Runtime's SimplifiedLayerNormalization over the last axis is the
// RmsNorm library operation with its epsilon attribute as a scalar operand,
// on the whole tensor or per head. SkipSimplifiedLayerNormalization
// normalizes input + skip; when input and skip are one value (the final
// norm of LFM2) the sum is still formed first, as ONNX Runtime does.

module {
  func.func @norms(%input: tensor<1x1x32xf32>, %weight: tensor<32xf32>,
                   %heads: tensor<1x4x8xf32>, %head_weight: tensor<8xf32>)
      -> (tensor<1x1x32xf32>, tensor<1x4x8xf32>, tensor<1x1x32xf32>,
          tensor<1x1x32xf32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %normed = "onnx.Custom"(%input, %weight)
        <{function_name = "SimplifiedLayerNormalization"}>
        {domain_name = "", epsilon = 9.99999974E-6 : f32}
        : (tensor<1x1x32xf32>, tensor<32xf32>) -> tensor<1x1x32xf32>
    %head_normed = "onnx.Custom"(%heads, %head_weight)
        <{function_name = "SimplifiedLayerNormalization"}>
        {axis = -1 : si64, domain_name = "", epsilon = 1.0E-6 : f32,
         stash_type = 1 : si64}
        : (tensor<1x4x8xf32>, tensor<8xf32>) -> tensor<1x4x8xf32>
    %final = "onnx.Custom"(%normed, %normed, %weight)
        <{function_name = "SkipSimplifiedLayerNormalization"}>
        {domain_name = "com.microsoft", epsilon = 9.99999974E-6 : f32}
        : (tensor<1x1x32xf32>, tensor<1x1x32xf32>, tensor<32xf32>)
        -> tensor<1x1x32xf32>
    %skipped:4 = "onnx.Custom"(%input, %normed, %weight)
        <{function_name = "SkipSimplifiedLayerNormalization"}>
        {domain_name = "com.microsoft", epsilon = 9.99999974E-6 : f32}
        : (tensor<1x1x32xf32>, tensor<1x1x32xf32>, tensor<32xf32>)
        -> (tensor<1x1x32xf32>, none, none, tensor<1x1x32xf32>)
    "onnx.Return"(%final, %head_normed, %skipped#0, %skipped#3)
        : (tensor<1x1x32xf32>, tensor<1x4x8xf32>, tensor<1x1x32xf32>,
           tensor<1x1x32xf32>) -> ()
  }

// CHECK-LABEL: func.func @norms
// CHECK-SAME: (%[[X:.*]]: tensor<1x1x32xf32>, %[[W:.*]]: tensor<32xf32>, %[[H:.*]]: tensor<1x4x8xf32>, %[[HW:.*]]: tensor<8xf32>)
// CHECK-DAG: %[[EPS:.*]] = onnx.Constant dense<9.99999974E-6> : tensor<f32>
// CHECK-DAG: %[[HEPS:.*]] = onnx.Constant dense<9.99999997E-7> : tensor<f32>
// CHECK-DAG: %[[N:.*]] = "onnx.Custom"(%[[X]], %[[W]], %[[EPS]]) <{function_name = "RmsNorm"}> {domain_name = "com.lemolatoon.udoncl"} : (tensor<1x1x32xf32>, tensor<32xf32>, tensor<f32>) -> tensor<1x1x32xf32>
// CHECK-DAG: %[[HN:.*]] = "onnx.Custom"(%[[H]], %[[HW]], %[[HEPS]]) <{function_name = "RmsNorm"}> {domain_name = "com.lemolatoon.udoncl"} : (tensor<1x4x8xf32>, tensor<8xf32>, tensor<f32>) -> tensor<1x4x8xf32>
// CHECK-DAG: %[[SUM:.*]] = "onnx.Add"(%[[N]], %[[N]]) : (tensor<1x1x32xf32>, tensor<1x1x32xf32>) -> tensor<1x1x32xf32>
// CHECK-DAG: %[[F:.*]] = "onnx.Custom"(%[[SUM]], %[[W]], %{{.*}}) <{function_name = "RmsNorm"}>
// CHECK-DAG: %[[SUM2:.*]] = "onnx.Add"(%[[X]], %[[N]])
// CHECK-DAG: %[[S:.*]] = "onnx.Custom"(%[[SUM2]], %[[W]], %{{.*}}) <{function_name = "RmsNorm"}>
// CHECK: onnx.Return %[[F]], %[[HN]], %[[S]], %[[SUM2]]
// CHECK-NOT: SimplifiedLayerNormalization

  // A normalization over more than the last axis, a used inverse standard
  // deviation or a bias stays as it is.
  func.func @kept(%input: tensor<1x4x8xf32>, %weight: tensor<4x8xf32>,
                  %small: tensor<8xf32>, %bias: tensor<8xf32>)
      -> (tensor<1x4x8xf32>, tensor<1x4x1xf32>, tensor<1x4x8xf32>) {
    %wide = "onnx.Custom"(%input, %weight)
        <{function_name = "SimplifiedLayerNormalization"}>
        {axis = 1 : si64, domain_name = "", epsilon = 9.99999974E-6 : f32}
        : (tensor<1x4x8xf32>, tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %with_stats:2 = "onnx.Custom"(%input, %small)
        <{function_name = "SimplifiedLayerNormalization"}>
        {domain_name = "", epsilon = 9.99999974E-6 : f32}
        : (tensor<1x4x8xf32>, tensor<8xf32>)
        -> (tensor<1x4x8xf32>, tensor<1x4x1xf32>)
    %biased = "onnx.Custom"(%input, %input, %small, %bias)
        <{function_name = "SkipSimplifiedLayerNormalization"}>
        {domain_name = "com.microsoft", epsilon = 9.99999974E-6 : f32}
        : (tensor<1x4x8xf32>, tensor<1x4x8xf32>, tensor<8xf32>, tensor<8xf32>)
        -> tensor<1x4x8xf32>
    "onnx.Return"(%wide, %with_stats#1, %biased)
        : (tensor<1x4x8xf32>, tensor<1x4x1xf32>, tensor<1x4x8xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @kept
// CHECK: <{function_name = "SimplifiedLayerNormalization"}> {axis = 1 : si64
// CHECK: <{function_name = "SimplifiedLayerNormalization"}>
// CHECK: <{function_name = "SkipSimplifiedLayerNormalization"}>
// CHECK-NOT: RmsNorm
