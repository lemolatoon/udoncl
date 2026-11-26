// RUN: %vrc-opt --udoncl-decompose-onnx-group-query-attention %s | %FileCheck %s

// The decomposition holds only under its contract. A GroupQueryAttention is
// kept when seqlens_k is not Cast(ReduceSum(mask) - 1) of a graph input
// mask, when the mask extent is not the past extent + 1, when more than one
// position is new, or when it rotates, windows or soft-caps.

module {
  func.func @runtime_lengths(
      %query: tensor<1x1x32xf32>, %key: tensor<1x1x16xf32>,
      %value: tensor<1x1x16xf32>, %past_key: tensor<1x2x5x8xf32>,
      %past_value: tensor<1x2x5x8xf32>, %seqlens: tensor<1xi32>,
      %total: tensor<i32>) -> tensor<1x1x32xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %attention:3 = "onnx.Custom"(%query, %key, %value, %past_key, %past_value,
                                 %seqlens, %total, %none, %none)
        <{function_name = "GroupQueryAttention"}>
        {domain_name = "com.microsoft", kv_num_heads = 2 : si64,
         num_heads = 4 : si64, scale = 1.250000e-01 : f32}
        : (tensor<1x1x32xf32>, tensor<1x1x16xf32>, tensor<1x1x16xf32>,
           tensor<1x2x5x8xf32>, tensor<1x2x5x8xf32>, tensor<1xi32>,
           tensor<i32>, none, none)
        -> (tensor<1x1x32xf32>, tensor<1x2x6x8xf32>, tensor<1x2x6x8xf32>)
    "onnx.Return"(%attention#0) : (tensor<1x1x32xf32>) -> ()
  }

// CHECK-LABEL: func.func @runtime_lengths
// CHECK: <{function_name = "GroupQueryAttention"}>

  func.func @short_mask(
      %query: tensor<1x1x32xf32>, %key: tensor<1x1x16xf32>,
      %value: tensor<1x1x16xf32>, %mask: tensor<1x5xi64>,
      %past_key: tensor<1x2x5x8xf32>, %past_value: tensor<1x2x5x8xf32>)
      -> tensor<1x1x32xf32> {
    %axes = onnx.Constant dense<1> : tensor<1xi64>
    %one = onnx.Constant dense<1> : tensor<1xi64>
    %index = onnx.Constant dense<1> : tensor<i64>
    %none = "onnx.NoValue"() {value} : () -> none
    %count = "onnx.ReduceSum"(%mask, %axes)
        <{keepdims = 0 : si64, noop_with_empty_axes = 0 : si64}>
        : (tensor<1x5xi64>, tensor<1xi64>) -> tensor<1xi64>
    %last = "onnx.Sub"(%count, %one) : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
    %seqlens = "onnx.Cast"(%last) <{saturate = 1 : si64, to = i32}>
        : (tensor<1xi64>) -> tensor<1xi32>
    %shape = "onnx.Shape"(%mask) <{start = 0 : si64}> : (tensor<1x5xi64>) -> tensor<2xi64>
    %extent = "onnx.Gather"(%shape, %index) <{axis = 0 : si64}>
        : (tensor<2xi64>, tensor<i64>) -> tensor<i64>
    %total = "onnx.Cast"(%extent) <{saturate = 1 : si64, to = i32}>
        : (tensor<i64>) -> tensor<i32>
    %attention:3 = "onnx.Custom"(%query, %key, %value, %past_key, %past_value,
                                 %seqlens, %total, %none, %none)
        <{function_name = "GroupQueryAttention"}>
        {domain_name = "com.microsoft", kv_num_heads = 2 : si64,
         num_heads = 4 : si64, scale = 1.250000e-01 : f32}
        : (tensor<1x1x32xf32>, tensor<1x1x16xf32>, tensor<1x1x16xf32>,
           tensor<1x2x5x8xf32>, tensor<1x2x5x8xf32>, tensor<1xi32>,
           tensor<i32>, none, none)
        -> (tensor<1x1x32xf32>, tensor<1x2x6x8xf32>, tensor<1x2x6x8xf32>)
    "onnx.Return"(%attention#0) : (tensor<1x1x32xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @short_mask
// CHECK: <{function_name = "GroupQueryAttention"}>
