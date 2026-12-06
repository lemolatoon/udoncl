// RUN: %vrc-opt --udoncl-split-onnx-oversized-batched-products %s | %FileCheck %s --check-prefix=DEFAULT
// RUN: %vrc-opt --udoncl-split-onnx-oversized-batched-products="device-cost-budget=2000000 fragment-weight=16 device-texel-format=rgba32_float emit-loop-plans=true" %s | %FileCheck %s --check-prefix=LOOP
// RUN: %vrc-opt --udoncl-split-onnx-oversized-batched-products="device-cost-budget=2000000 fragment-weight=16 device-texel-format=rgba32_float emit-loop-plans=true" %s 2>&1 | %FileCheck %s --check-prefix=FALLBACK

// Increasing the number of query tiles from 8 to 32 changes the loop bound,
// without multiplying the attention operations retained for Host planning.
// DEFAULT-LABEL: func.func @eight_tiles
// DEFAULT-NOT: udoncl.attention_tile_plan
// DEFAULT: onnx.Softmax
// DEFAULT-SAME: tensor<1x64x1024xf32>
// LOOP-LABEL: func.func @eight_tiles
// LOOP: onnx.Softmax
// LOOP-NOT: onnx.Softmax
// LOOP: udoncl.attention_tile_plan
// LOOP-SAME: query_rows = 8
// LOOP: onnx.Return
func.func @eight_tiles(%q: tensor<1x64x4xf32>, %k: tensor<1x4x1024xf32>, %v: tensor<1x1024x4xf32>) -> tensor<1x64x4xf32> {
  %scores = "onnx.MatMul"(%q, %k) : (tensor<1x64x4xf32>, tensor<1x4x1024xf32>) -> tensor<1x64x1024xf32>
  %weights = "onnx.Softmax"(%scores) {axis = -1 : si64} : (tensor<1x64x1024xf32>) -> tensor<1x64x1024xf32>
  %result = "onnx.MatMul"(%weights, %v) : (tensor<1x64x1024xf32>, tensor<1x1024x4xf32>) -> tensor<1x64x4xf32>
  onnx.Return %result : tensor<1x64x4xf32>
}

// DEFAULT-LABEL: func.func @thirty_two_tiles
// DEFAULT-NOT: udoncl.attention_tile_plan
// DEFAULT: onnx.Softmax
// DEFAULT-SAME: tensor<1x256x1024xf32>
// LOOP-LABEL: func.func @thirty_two_tiles
// LOOP: onnx.Softmax
// LOOP-NOT: onnx.Softmax
// LOOP: udoncl.attention_tile_plan
// LOOP-SAME: query_rows = 8
// LOOP: onnx.Return
func.func @thirty_two_tiles(%q: tensor<1x256x4xf32>, %k: tensor<1x4x1024xf32>, %v: tensor<1x1024x4xf32>) -> tensor<1x256x4xf32> {
  %scores = "onnx.MatMul"(%q, %k) : (tensor<1x256x4xf32>, tensor<1x4x1024xf32>) -> tensor<1x256x1024xf32>
  %weights = "onnx.Softmax"(%scores) {axis = -1 : si64} : (tensor<1x256x1024xf32>) -> tensor<1x256x1024xf32>
  %result = "onnx.MatMul"(%weights, %v) : (tensor<1x256x1024xf32>, tensor<1x1024x4xf32>) -> tensor<1x256x4xf32>
  onnx.Return %result : tensor<1x256x4xf32>
}

// The first carry planner needs a whole power-of-two tree. Preserve the
// existing correct static attention partition for three groups of tiles.
// FALLBACK: warning: could not prove a reusable compact attention loop; retained the static attention partition
// FALLBACK-LABEL: func.func @non_power_of_two
// FALLBACK-NOT: udoncl.attention_tile_plan
// FALLBACK: onnx.Softmax
// FALLBACK-SAME: tensor<1x8x1024xf32>
// FALLBACK-NOT: udoncl.attention_tile_plan
// FALLBACK: onnx.Return
func.func @non_power_of_two(%q: tensor<3x64x4xf32>, %k: tensor<3x4x1024xf32>, %v: tensor<3x1024x4xf32>) -> tensor<3x64x4xf32> {
  %scores = "onnx.MatMul"(%q, %k) : (tensor<3x64x4xf32>, tensor<3x4x1024xf32>) -> tensor<3x64x1024xf32>
  %weights = "onnx.Softmax"(%scores) {axis = -1 : si64} : (tensor<3x64x1024xf32>) -> tensor<3x64x1024xf32>
  %result = "onnx.MatMul"(%weights, %v) : (tensor<3x64x1024xf32>, tensor<3x1024x4xf32>) -> tensor<3x64x4xf32>
  onnx.Return %result : tensor<3x64x4xf32>
}
