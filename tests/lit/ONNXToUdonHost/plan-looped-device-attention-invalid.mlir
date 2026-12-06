// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --verify-diagnostics %s

func.func private @query_key(tensor<1x64x4xf32>, tensor<1x4x1024xf32>) -> tensor<1x64x1024xf32> attributes {
  udon.onnx.operation = "MatMul", udon.onnx.provider = "udonblasSgemm"
}
func.func private @softmax(tensor<1x64x1024xf32>) -> tensor<1x64x1024xf32> attributes {
  udon.onnx.operation = "Softmax", udon.onnx.provider = "udondnnSoftmaxForward"
}
func.func private @probability_value(tensor<1x64x1024xf32>, tensor<1x1024x4xf32>) -> tensor<1x64x4xf32> attributes {
  udon.onnx.operation = "MatMul", udon.onnx.provider = "udonblasSgemm"
}

func.func @main_graph(%q: tensor<1x64x4xf32>, %k: tensor<1x4x1024xf32>, %v: tensor<1x1024x4xf32>) -> tensor<1x64x4xf32> {
  %scores = func.call @query_key(%q, %k) : (tensor<1x64x4xf32>, tensor<1x4x1024xf32>) -> tensor<1x64x1024xf32>
  %weights = func.call @softmax(%scores) {udon.onnx.attributes = {axis = -1 : si64}} : (tensor<1x64x1024xf32>) -> tensor<1x64x1024xf32>
  // 7 query rows cannot tile 64. Reject the imported claim rather than
  // partially filling the old output or reading beyond an input.
  // expected-error @+1 {{invalid static ONNX attention tile plan}}
  %result = func.call @probability_value(%weights, %v) {
    udon.onnx.attributes = {udoncl.attention_tile_plan = {
      device_cost = 2000000 : i64, fragment_weight = 16 : i64,
      query_rows = 7 : i64, texel_format = "rgba32_float"
    }}
  } : (tensor<1x64x1024xf32>, tensor<1x1024x4xf32>) -> tensor<1x64x4xf32>
  return %result : tensor<1x64x4xf32>
}
