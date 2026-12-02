// RUN: %vrc-opt --split-input-file --verify-diagnostics --udoncl-validate-onnx-host-graph %s

// The Device implements ONNX LayerNormalization with a bias, statistics in
// float32 (stash_type 1), and a scale and bias that broadcast to the input,
// as the operator's function body multiplies and adds them. Anything else is
// rejected rather than computed differently.

func.func private @__udon_onnx_layernormalization(tensor<2x8xf32>, tensor<8xf32>, none) -> tensor<2x8xf32>
    attributes {udon.onnx.operation = "LayerNormalization", udon.onnx.provider = "udonatenLayerNorm"}
func.func @main_graph(%x: tensor<2x8xf32> {onnx.name = "x"}, %scale: tensor<8xf32> {onnx.name = "scale"})
    -> (tensor<2x8xf32> {onnx.name = "y"}) {
  %none = builtin.unrealized_conversion_cast to none
  // expected-error @below {{ONNX LayerNormalization without a bias input is not supported}}
  %y = func.call @__udon_onnx_layernormalization(%x, %scale, %none) {udon.onnx.attributes = {axis = -1 : si64}}
      : (tensor<2x8xf32>, tensor<8xf32>, none) -> tensor<2x8xf32>
  return %y : tensor<2x8xf32>
}

// -----

func.func private @__udon_onnx_layernormalization(tensor<2x8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<2x8xf32>
    attributes {udon.onnx.operation = "LayerNormalization", udon.onnx.provider = "udonatenLayerNorm"}
func.func @main_graph(%x: tensor<2x8xf32> {onnx.name = "x"}, %scale: tensor<8xf32> {onnx.name = "scale"},
                      %bias: tensor<8xf32> {onnx.name = "bias"}) -> (tensor<2x8xf32> {onnx.name = "y"}) {
  // expected-error @below {{ONNX LayerNormalization with stash_type 11 is not supported}}
  %y = func.call @__udon_onnx_layernormalization(%x, %scale, %bias) {udon.onnx.attributes = {axis = -1 : si64, stash_type = 11 : si64}}
      : (tensor<2x8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<2x8xf32>
  return %y : tensor<2x8xf32>
}

// -----

func.func private @__udon_onnx_layernormalization(tensor<2x8xf32>, tensor<3xf32>, tensor<8xf32>) -> tensor<2x8xf32>
    attributes {udon.onnx.operation = "LayerNormalization", udon.onnx.provider = "udonatenLayerNorm"}
func.func @main_graph(%x: tensor<2x8xf32> {onnx.name = "x"}, %scale: tensor<3xf32> {onnx.name = "scale"},
                      %bias: tensor<8xf32> {onnx.name = "bias"}) -> (tensor<2x8xf32> {onnx.name = "y"}) {
  // expected-error @below {{ONNX LayerNormalization scale and bias must broadcast to its input}}
  %y = func.call @__udon_onnx_layernormalization(%x, %scale, %bias) {udon.onnx.attributes = {axis = -1 : si64}}
      : (tensor<2x8xf32>, tensor<3xf32>, tensor<8xf32>) -> tensor<2x8xf32>
  return %y : tensor<2x8xf32>
}
