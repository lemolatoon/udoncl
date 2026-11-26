// RUN: %vrc-opt --udoncl-infer-onnx-shapes %s | %FileCheck %s

// ONNX Runtime contrib operators keep the shapes their contracts define, so
// shapes propagate through a quantized decoder layer: GatherBlockQuantized
// unpacks two 4-bit elements per byte along its quantize axis and gathers
// rows by the index shape; (Skip)SimplifiedLayerNormalization and
// RotaryEmbedding keep the shape of their input; GroupQueryAttention returns
// the query shape.

module {
  func.func @main_graph(%data: tensor<64x16xui8>, %ids: tensor<1x1xi64>,
                        %scales: tensor<64x1xf32>, %zero: tensor<64x1xui8>,
                        %weight: tensor<32xf32>, %head_weight: tensor<8xf32>,
                        %positions: tensor<1x1xi64>, %cache: tensor<128x4xf32>,
                        %past_key: tensor<1x2x?x8xf32>,
                        %past_value: tensor<1x2x?x8xf32>,
                        %seqlens: tensor<1xi32>, %total: tensor<i32>)
      -> tensor<*xf32> {
    %head_shape = onnx.Constant dense<[1, 4, 8]> : tensor<3xi64>
    %flat_shape = onnx.Constant dense<[1, 1, 32]> : tensor<3xi64>
    %none = "onnx.NoValue"() {value} : () -> none
    %embedded = "onnx.Custom"(%data, %ids, %scales, %zero)
        <{function_name = "GatherBlockQuantized"}>
        {bits = 4 : si64, block_size = 32 : si64, domain_name = "com.microsoft",
         gather_axis = 0 : si64, quantize_axis = 1 : si64}
        : (tensor<64x16xui8>, tensor<1x1xi64>, tensor<64x1xf32>,
           tensor<64x1xui8>) -> tensor<*xf32>
    %normed = "onnx.Custom"(%embedded, %weight)
        <{function_name = "SimplifiedLayerNormalization"}>
        {domain_name = "", epsilon = 9.99999974E-6 : f32}
        : (tensor<*xf32>, tensor<32xf32>) -> tensor<*xf32>
    %heads = "onnx.Reshape"(%normed, %head_shape) {allowzero = 0 : si64}
        : (tensor<*xf32>, tensor<3xi64>) -> tensor<*xf32>
    %head_normed = "onnx.Custom"(%heads, %head_weight)
        <{function_name = "SimplifiedLayerNormalization"}>
        {domain_name = "", epsilon = 9.99999974E-6 : f32}
        : (tensor<*xf32>, tensor<8xf32>) -> tensor<*xf32>
    %flat = "onnx.Reshape"(%head_normed, %flat_shape) {allowzero = 0 : si64}
        : (tensor<*xf32>, tensor<3xi64>) -> tensor<*xf32>
    %rotated = "onnx.Custom"(%flat, %positions, %cache, %cache)
        <{function_name = "RotaryEmbedding"}>
        {domain_name = "com.microsoft", interleaved = 0 : si64,
         num_heads = 0 : si64, rotary_embedding_dim = 0 : si64}
        : (tensor<*xf32>, tensor<1x1xi64>, tensor<128x4xf32>,
           tensor<128x4xf32>) -> tensor<*xf32>
    %attention:3 = "onnx.Custom"(%rotated, %normed, %normed, %past_key,
                                 %past_value, %seqlens, %total, %none, %none)
        <{function_name = "GroupQueryAttention"}>
        {do_rotary = 0 : si64, domain_name = "com.microsoft",
         kv_num_heads = 2 : si64, local_window_size = -1 : si64,
         num_heads = 4 : si64, rotary_interleaved = 0 : si64,
         scale = 0.353553385 : f32, softcap = 0.0 : f32}
        : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<1x2x?x8xf32>,
           tensor<1x2x?x8xf32>, tensor<1xi32>, tensor<i32>, none, none)
        -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>)
    %final = "onnx.Custom"(%attention#0, %attention#0, %weight)
        <{function_name = "SkipSimplifiedLayerNormalization"}>
        {domain_name = "com.microsoft", epsilon = 9.99999974E-6 : f32}
        : (tensor<*xf32>, tensor<*xf32>, tensor<32xf32>) -> tensor<*xf32>
    "onnx.Return"(%final) : (tensor<*xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @main_graph({{.*}}) -> tensor<1x1x32xf32>
// CHECK: "onnx.Custom"({{.*}}) <{function_name = "GatherBlockQuantized"}> {{.*}} -> tensor<1x1x32xf32>
// CHECK: "onnx.Custom"({{.*}}) <{function_name = "SimplifiedLayerNormalization"}> {{.*}} -> tensor<1x1x32xf32>
// CHECK: "onnx.Custom"({{.*}}) <{function_name = "SimplifiedLayerNormalization"}> {{.*}} : (tensor<1x4x8xf32>, tensor<8xf32>) -> tensor<1x4x8xf32>
// CHECK: "onnx.Custom"({{.*}}) <{function_name = "RotaryEmbedding"}> {{.*}} : (tensor<1x1x32xf32>, {{.*}}) -> tensor<1x1x32xf32>
// CHECK: "onnx.Custom"({{.*}}) <{function_name = "GroupQueryAttention"}> {{.*}} -> (tensor<1x1x32xf32>, tensor<*xf32>, tensor<*xf32>)
// CHECK: "onnx.Custom"({{.*}}) <{function_name = "SkipSimplifiedLayerNormalization"}> {{.*}} -> tensor<1x1x32xf32>
