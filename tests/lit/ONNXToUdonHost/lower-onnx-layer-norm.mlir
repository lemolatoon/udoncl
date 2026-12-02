// RUN: %vrc-opt --split-input-file --verify-diagnostics --udoncl-lower-onnx-to-host %s | %FileCheck %s

// ONNX LayerNormalization is an UdonATen layer norm (ATen native_layer_norm).
// Its optional Mean and InvStdDev outputs, typed none when the model does
// not produce them, are not results of the provider call; a model that
// reads one is rejected.

// CHECK-LABEL: func.func private @__udon_onnx_layernormalization_0(tensor<2x8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<2x8xf32>
// CHECK-SAME: udon.onnx.operation = "LayerNormalization"
// CHECK-SAME: udon.onnx.provider = "udonatenLayerNorm"
// CHECK: %[[Y:.*]] = call @__udon_onnx_layernormalization_0(%arg0, %arg1, %arg2) {udon.onnx.attributes = {axis = -1 : si64, epsilon = 9.99999974E-6 : f32, stash_type = 1 : si64}}
// CHECK: return %[[Y]]
func.func @main_graph(%x: tensor<2x8xf32>, %scale: tensor<8xf32>,
                      %bias: tensor<8xf32>) -> tensor<2x8xf32> {
  %y, %mean, %inv = "onnx.LayerNormalization"(%x, %scale, %bias)
      <{axis = -1 : si64, epsilon = 9.99999974E-6 : f32, stash_type = 1 : si64}>
      : (tensor<2x8xf32>, tensor<8xf32>, tensor<8xf32>)
      -> (tensor<2x8xf32>, none, none)
  "onnx.Return"(%y) : (tensor<2x8xf32>) -> ()
}

// -----

func.func @main_graph(%x: tensor<2x8xf32>, %scale: tensor<8xf32>,
                      %bias: tensor<8xf32>) -> (tensor<2x8xf32>, none) {
  // expected-error @below {{ONNX operator LayerNormalization has an absent output that is read}}
  %y, %mean, %inv = "onnx.LayerNormalization"(%x, %scale, %bias)
      <{axis = -1 : si64, epsilon = 9.99999974E-6 : f32, stash_type = 1 : si64}>
      : (tensor<2x8xf32>, tensor<8xf32>, tensor<8xf32>)
      -> (tensor<2x8xf32>, none, none)
  "onnx.Return"(%y, %mean) : (tensor<2x8xf32>, none) -> ()
}
