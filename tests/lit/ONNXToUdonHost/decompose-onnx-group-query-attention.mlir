// RUN: %vrc-opt --split-input-file --udoncl-decompose-onnx-group-query-attention %s | %FileCheck %s

// com.microsoft::GroupQueryAttention of one new position over a past of
// `past` positions, under the contract that the attention mask is all ones:
// its seqlens_k is Cast(ReduceSum(mask) - 1) and its total_sequence_length
// Cast(mask extent), the mask extent is past + 1, so the attention reads the
// whole past and the new position. The presents are Concat(past, new) along
// the sequence axis (the in-place Concat of a bounded past), the key and
// value heads are repeated for their query groups as a Llama export does,
// and the attention is MatMul(Q, K^T * scale), Softmax, MatMul(P, V).

module {
  func.func @attention(
      %query: tensor<1x1x32xf32>, %key: tensor<1x1x16xf32>,
      %value: tensor<1x1x16xf32>,
      %mask: tensor<1x?xi64> {udoncl.dim_exprs = [{axis = 1 : i64, offset = 1 : i64, symbol = "past"}]},
      %past_key: tensor<1x2x?x8xf32> {udoncl.dim_exprs = [{axis = 2 : i64, offset = 0 : i64, symbol = "past"}]},
      %past_value: tensor<1x2x?x8xf32> {udoncl.dim_exprs = [{axis = 2 : i64, offset = 0 : i64, symbol = "past"}]})
      -> (tensor<1x1x32xf32>, tensor<1x2x?x8xf32>, tensor<1x2x?x8xf32>) {
    %axes = onnx.Constant dense<1> : tensor<1xi64>
    %minus_one = onnx.Constant dense<-1> : tensor<1xi64>
    %zero = onnx.Constant dense<0> : tensor<1xi64>
    %none = "onnx.NoValue"() {value} : () -> none
    %count = "onnx.ReduceSum"(%mask, %axes)
        <{keepdims = 0 : si64, noop_with_empty_axes = 0 : si64}>
        : (tensor<1x?xi64>, tensor<1xi64>) -> tensor<1xi64>
    %last = "onnx.Add"(%count, %minus_one)
        : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
    %seqlens = "onnx.Cast"(%last) <{saturate = 1 : si64, to = i32}>
        : (tensor<1xi64>) -> tensor<1xi32>
    %extent = "onnx.Dim"(%mask) <{axis = 1 : si64}> : (tensor<1x?xi64>) -> tensor<1xi64>
    %scalar = "onnx.Squeeze"(%extent, %zero) : (tensor<1xi64>, tensor<1xi64>) -> tensor<i64>
    %total = "onnx.Cast"(%scalar) <{saturate = 1 : si64, to = i32}>
        : (tensor<i64>) -> tensor<i32>
    %attention:3 = "onnx.Custom"(%query, %key, %value, %past_key, %past_value,
                                 %seqlens, %total, %none, %none)
        <{function_name = "GroupQueryAttention"}>
        {do_rotary = 0 : si64, domain_name = "com.microsoft",
         kv_num_heads = 2 : si64, local_window_size = -1 : si64,
         num_heads = 4 : si64, rotary_interleaved = 0 : si64,
         scale = 1.250000e-01 : f32, softcap = 0.000000e+00 : f32}
        : (tensor<1x1x32xf32>, tensor<1x1x16xf32>, tensor<1x1x16xf32>,
           tensor<1x2x?x8xf32>, tensor<1x2x?x8xf32>, tensor<1xi32>,
           tensor<i32>, none, none)
        -> (tensor<1x1x32xf32>, tensor<1x2x?x8xf32>, tensor<1x2x?x8xf32>)
    "onnx.Return"(%attention#0, %attention#1, %attention#2)
        : (tensor<1x1x32xf32>, tensor<1x2x?x8xf32>, tensor<1x2x?x8xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @attention
// CHECK-SAME: (%[[Q:[^:]*]]: tensor<1x1x32xf32>, %[[K:[^:]*]]: tensor<1x1x16xf32>, %[[V:[^:]*]]: tensor<1x1x16xf32>, %[[MASK:[^:]*]]: tensor<1x?xi64> {{.*}}, %[[PK:[^:]*]]: tensor<1x2x?x8xf32> {{.*}}, %[[PV:[^:]*]]: tensor<1x2x?x8xf32> {{.*}})
// CHECK-DAG: %[[SCALE:.*]] = arith.constant dense<1.250000e-01> : tensor<1xf32>
// CHECK-DAG: %[[REPEAT:.*]] = arith.constant dense<[1, 2, 2, 1, 8]> : tensor<5xi64>
// CHECK-DAG: %[[MERGE:.*]] = arith.constant dense<[1, 4, -1, 8]> : tensor<4xi64>
// CHECK: %[[KH:.*]] = "onnx.Reshape"(%[[K]], %{{.*}}) {{.*}} -> tensor<1x1x2x8xf32>
// CHECK: %[[KN:.*]] = "onnx.Transpose"(%[[KH]]) <{perm = [0, 2, 1, 3]}> {{.*}} -> tensor<1x2x1x8xf32>
// CHECK: %[[PRESENT_K:.*]] = "onnx.Concat"(%[[PK]], %[[KN]]) <{axis = 2 : si64}> : (tensor<1x2x?x8xf32>, tensor<1x2x1x8xf32>) -> tensor<1x2x?x8xf32>
// CHECK: %[[VH:.*]] = "onnx.Reshape"(%[[V]], %{{.*}}) {{.*}} -> tensor<1x1x2x8xf32>
// CHECK: %[[VN:.*]] = "onnx.Transpose"(%[[VH]]) <{perm = [0, 2, 1, 3]}> {{.*}} -> tensor<1x2x1x8xf32>
// CHECK: %[[PRESENT_V:.*]] = "onnx.Concat"(%[[PV]], %[[VN]]) <{axis = 2 : si64}> : (tensor<1x2x?x8xf32>, tensor<1x2x1x8xf32>) -> tensor<1x2x?x8xf32>
// CHECK: %[[QH:.*]] = "onnx.Reshape"(%[[Q]], %{{.*}}) {{.*}} -> tensor<1x1x4x8xf32>
// CHECK: %[[QN:.*]] = "onnx.Transpose"(%[[QH]]) <{perm = [0, 2, 1, 3]}> {{.*}} -> tensor<1x4x1x8xf32>
// CHECK: %[[KU:.*]] = "onnx.Unsqueeze"(%[[PRESENT_K]], %{{.*}}) : {{.*}} -> tensor<1x2x1x?x8xf32>
// CHECK: %[[KE:.*]] = "onnx.Expand"(%[[KU]], %[[REPEAT]]) : {{.*}} -> tensor<1x2x2x?x8xf32>
// CHECK: %[[KR:.*]] = "onnx.Reshape"(%[[KE]], %[[MERGE]]) {{.*}} -> tensor<1x4x?x8xf32>
// CHECK: %[[KT:.*]] = "onnx.Transpose"(%[[KR]]) <{perm = [0, 1, 3, 2]}> {{.*}} -> tensor<1x4x8x?xf32>
// CHECK: %[[KS:.*]] = "onnx.Mul"(%[[KT]], %[[SCALE]]) : (tensor<1x4x8x?xf32>, tensor<1xf32>) -> tensor<1x4x8x?xf32>
// CHECK: %[[SCORES:.*]] = "onnx.MatMul"(%[[QN]], %[[KS]]) : (tensor<1x4x1x8xf32>, tensor<1x4x8x?xf32>) -> tensor<1x4x1x?xf32>
// CHECK: %[[PROBS:.*]] = "onnx.Softmax"(%[[SCORES]]) <{axis = -1 : si64}> : (tensor<1x4x1x?xf32>) -> tensor<1x4x1x?xf32>
// CHECK: %[[VU:.*]] = "onnx.Unsqueeze"(%[[PRESENT_V]], %{{.*}})
// CHECK: %[[VE:.*]] = "onnx.Expand"(%[[VU]], %[[REPEAT]])
// CHECK: %[[VR:.*]] = "onnx.Reshape"(%[[VE]], %[[MERGE]]) {{.*}} -> tensor<1x4x?x8xf32>
// CHECK: %[[CONTEXT:.*]] = "onnx.MatMul"(%[[PROBS]], %[[VR]]) : (tensor<1x4x1x?xf32>, tensor<1x4x?x8xf32>) -> tensor<1x4x1x8xf32>
// CHECK: %[[CT:.*]] = "onnx.Transpose"(%[[CONTEXT]]) <{perm = [0, 2, 1, 3]}> {{.*}} -> tensor<1x1x4x8xf32>
// CHECK: %[[OUT:.*]] = "onnx.Reshape"(%[[CT]], %{{.*}}) {{.*}} -> tensor<1x1x32xf32>
// CHECK-NOT: GroupQueryAttention
// CHECK: onnx.Return %[[OUT]], %[[PRESENT_K]], %[[PRESENT_V]]

// -----

// With a static past the import folds Cast(mask.shape[1]) to a constant;
// a constant equal to the static mask extent is the same contract.

module {
  func.func @static_past(
      %query: tensor<1x1x32xf32>, %key: tensor<1x1x16xf32>,
      %value: tensor<1x1x16xf32>, %mask: tensor<1x4xi64>,
      %past_key: tensor<1x2x3x8xf32>, %past_value: tensor<1x2x3x8xf32>)
      -> (tensor<1x1x32xf32>, tensor<1x2x4x8xf32>, tensor<1x2x4x8xf32>) {
    %axes = onnx.Constant dense<1> : tensor<1xi64>
    %one = onnx.Constant dense<1> : tensor<1xi64>
    %four = onnx.Constant dense<4> : tensor<i32>
    %none = "onnx.NoValue"() {value} : () -> none
    %count = "onnx.ReduceSum"(%mask, %axes)
        <{keepdims = 0 : si64, noop_with_empty_axes = 0 : si64}>
        : (tensor<1x4xi64>, tensor<1xi64>) -> tensor<1xi64>
    %last = "onnx.Sub"(%count, %one) : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi64>
    %seqlens = "onnx.Cast"(%last) <{saturate = 1 : si64, to = i32}>
        : (tensor<1xi64>) -> tensor<1xi32>
    %attention:3 = "onnx.Custom"(%query, %key, %value, %past_key, %past_value,
                                 %seqlens, %four, %none, %none)
        <{function_name = "GroupQueryAttention"}>
        {domain_name = "com.microsoft", kv_num_heads = 2 : si64,
         num_heads = 4 : si64, scale = 1.250000e-01 : f32}
        : (tensor<1x1x32xf32>, tensor<1x1x16xf32>, tensor<1x1x16xf32>,
           tensor<1x2x3x8xf32>, tensor<1x2x3x8xf32>, tensor<1xi32>,
           tensor<i32>, none, none)
        -> (tensor<1x1x32xf32>, tensor<1x2x4x8xf32>, tensor<1x2x4x8xf32>)
    "onnx.Return"(%attention#0, %attention#1, %attention#2)
        : (tensor<1x1x32xf32>, tensor<1x2x4x8xf32>, tensor<1x2x4x8xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @static_past
// CHECK: "onnx.Concat"({{.*}}) <{axis = 2 : si64}> : (tensor<1x2x3x8xf32>, tensor<1x2x1x8xf32>) -> tensor<1x2x4x8xf32>
// CHECK-NOT: GroupQueryAttention
