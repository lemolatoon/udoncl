// RUN: %vrc-opt --udoncl-decompose-onnx-rotary-embedding %s | %FileCheck %s

// com.microsoft::RotaryEmbedding (non-interleaved, full rotary dimension) of
// X[B, S, N * H] with caches [P, H / 2] is, per head,
//   X * concat(cos, cos) + concat(-X[H/2:], X[:H/2]) * concat(sin, sin)
// with cos and sin the cache rows of the position ids: the rotate-half form
// of a Hugging Face Llama export. The cache rows are gathered once per
// cache and position ids, so the query and key rotations share them.

module {
  func.func @rotary(%q: tensor<1x1x32xf32>, %k: tensor<1x1x16xf32>,
                    %positions: tensor<1x1xi64>,
                    %cos: tensor<128x4xf32>, %sin: tensor<128x4xf32>)
      -> (tensor<1x1x32xf32>, tensor<1x1x16xf32>) {
    %q_rotated = "onnx.Custom"(%q, %positions, %cos, %sin)
        <{function_name = "RotaryEmbedding"}>
        {domain_name = "com.microsoft", interleaved = 0 : si64,
         num_heads = 0 : si64, rotary_embedding_dim = 0 : si64}
        : (tensor<1x1x32xf32>, tensor<1x1xi64>, tensor<128x4xf32>,
           tensor<128x4xf32>) -> tensor<1x1x32xf32>
    %k_rotated = "onnx.Custom"(%k, %positions, %cos, %sin)
        <{function_name = "RotaryEmbedding"}>
        {domain_name = "com.microsoft", interleaved = 0 : si64,
         num_heads = 2 : si64, rotary_embedding_dim = 0 : si64}
        : (tensor<1x1x16xf32>, tensor<1x1xi64>, tensor<128x4xf32>,
           tensor<128x4xf32>) -> tensor<1x1x16xf32>
    "onnx.Return"(%q_rotated, %k_rotated)
        : (tensor<1x1x32xf32>, tensor<1x1x16xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @rotary
// CHECK-SAME: (%[[Q:.*]]: tensor<1x1x32xf32>, %[[K:.*]]: tensor<1x1x16xf32>, %[[P:.*]]: tensor<1x1xi64>, %[[COS:.*]]: tensor<128x4xf32>, %[[SIN:.*]]: tensor<128x4xf32>)
// CHECK: %[[C:.*]] = "onnx.Gather"(%[[COS]], %[[P]]) <{axis = 0 : si64}> : (tensor<128x4xf32>, tensor<1x1xi64>) -> tensor<1x1x4xf32>
// CHECK: %[[CU:.*]] = "onnx.Unsqueeze"(%[[C]], %{{.*}}) : (tensor<1x1x4xf32>, tensor<1xi64>) -> tensor<1x1x1x4xf32>
// CHECK: %[[C2:.*]] = "onnx.Concat"(%[[CU]], %[[CU]]) <{axis = 3 : si64}> : (tensor<1x1x1x4xf32>, tensor<1x1x1x4xf32>) -> tensor<1x1x1x8xf32>
// CHECK: %[[S:.*]] = "onnx.Gather"(%[[SIN]], %[[P]]) <{axis = 0 : si64}>
// CHECK: %[[SU:.*]] = "onnx.Unsqueeze"(%[[S]], %{{.*}})
// CHECK: %[[S2:.*]] = "onnx.Concat"(%[[SU]], %[[SU]]) <{axis = 3 : si64}>
// CHECK: %[[X:.*]] = "onnx.Reshape"(%[[Q]], %{{.*}}) {{.*}} -> tensor<1x1x4x8xf32>
// CHECK: %[[LO:.*]] = "onnx.Slice"(%[[X]], {{.*}}) : {{.*}} -> tensor<1x1x4x4xf32>
// CHECK: %[[HI:.*]] = "onnx.Slice"(%[[X]], {{.*}}) : {{.*}} -> tensor<1x1x4x4xf32>
// CHECK: %[[NEG:.*]] = "onnx.Neg"(%[[HI]])
// CHECK: %[[ROT:.*]] = "onnx.Concat"(%[[NEG]], %[[LO]]) <{axis = 3 : si64}> {{.*}} -> tensor<1x1x4x8xf32>
// CHECK: %[[XC:.*]] = "onnx.Mul"(%[[X]], %[[C2]]) : (tensor<1x1x4x8xf32>, tensor<1x1x1x8xf32>) -> tensor<1x1x4x8xf32>
// CHECK: %[[RS:.*]] = "onnx.Mul"(%[[ROT]], %[[S2]])
// CHECK: %[[SUM:.*]] = "onnx.Add"(%[[XC]], %[[RS]])
// CHECK: %[[QR:.*]] = "onnx.Reshape"(%[[SUM]], %{{.*}}) {{.*}} -> tensor<1x1x32xf32>
// CHECK-NOT: "onnx.Gather"
// CHECK: "onnx.Reshape"(%[[K]], %{{.*}}) {{.*}} -> tensor<1x1x2x8xf32>
// CHECK: "onnx.Mul"(%{{.*}}, %[[C2]]) : (tensor<1x1x2x8xf32>, tensor<1x1x1x8xf32>) -> tensor<1x1x2x8xf32>
// CHECK: "onnx.Mul"(%{{.*}}, %[[S2]])
// CHECK: %[[KR:.*]] = "onnx.Reshape"({{.*}}) -> tensor<1x1x16xf32>
// CHECK-NOT: RotaryEmbedding
// CHECK: onnx.Return %[[QR]], %[[KR]]
