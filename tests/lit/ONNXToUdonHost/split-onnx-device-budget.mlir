// RUN: %vrc-opt --udoncl-split-onnx-oversized-batched-products %s | %FileCheck %s --check-prefix=BASE
// RUN: %vrc-opt --udoncl-split-onnx-oversized-batched-products="device-cost-budget=1000 fragment-weight=16 device-texel-format=rgba32_float" %s | %FileCheck %s --check-prefix=TOO-SMALL
// RUN: %vrc-opt --udoncl-split-onnx-oversized-batched-products="device-cost-budget=2000000 fragment-weight=16 device-texel-format=rgba32_float" %s | %FileCheck %s --check-prefix=BUDGET

// The scores fit a Device buffer. The target's budget makes query rows
// independent scheduling chunks without cutting the Softmax reduction axis.
// BASE-LABEL: func.func @keys
// BASE-NOT: onnx.Slice
// BASE: onnx.Softmax
// BASE-SAME: tensor<2x8x8xf32>
// A logical tile fits 1000 units, but the physical 8192-word minimum launch
// times 50 units per word exceeds it even for a single query row.
// TOO-SMALL-LABEL: func.func @keys
// TOO-SMALL-NOT: onnx.Slice
// TOO-SMALL: onnx.Softmax
// TOO-SMALL-SAME: tensor<2x8x8xf32>
func.func @keys(%q: tensor<2x8x4xf32>, %k: tensor<2x4x8xf32>, %v: tensor<2x8x4xf32>) -> tensor<2x8x4xf32> {
  %s = "onnx.MatMul"(%q, %k) : (tensor<2x8x4xf32>, tensor<2x4x8xf32>) -> tensor<2x8x8xf32>
  %p = "onnx.Softmax"(%s) {axis = -1 : si64} : (tensor<2x8x8xf32>) -> tensor<2x8x8xf32>
  %o = "onnx.MatMul"(%p, %v) : (tensor<2x8x8xf32>, tensor<2x8x4xf32>) -> tensor<2x8x4xf32>
  onnx.Return %o : tensor<2x8x4xf32>
}

// BUDGET-LABEL: func.func @long_keys
// BUDGET: onnx.Slice
// BUDGET: onnx.Softmax
// BUDGET-SAME: tensor<1x{{[0-9]+}}x1024xf32>
// BUDGET: onnx.Softmax
// BUDGET-NOT: onnx.Softmax
// BUDGET: onnx.Concat
// BUDGET: onnx.Softmax
// BUDGET: onnx.Return
func.func @long_keys(%q: tensor<2x32x4xf32>, %k: tensor<2x4x1024xf32>, %v: tensor<2x1024x4xf32>) -> tensor<2x32x4xf32> {
  %s = "onnx.MatMul"(%q, %k) : (tensor<2x32x4xf32>, tensor<2x4x1024xf32>) -> tensor<2x32x1024xf32>
  %p = "onnx.Softmax"(%s) {axis = -1 : si64} : (tensor<2x32x1024xf32>) -> tensor<2x32x1024xf32>
  %o = "onnx.MatMul"(%p, %v) : (tensor<2x32x1024xf32>, tensor<2x1024x4xf32>) -> tensor<2x32x4xf32>
  onnx.Return %o : tensor<2x32x4xf32>
}

// BUDGET-LABEL: func.func @no_batch
// BUDGET: onnx.Slice
// BUDGET: onnx.Softmax
// BUDGET-SAME: tensor<1x8x1024xf32>
// BUDGET: onnx.Concat
// BUDGET: onnx.Return
func.func @no_batch(%q: tensor<32x4xf32>, %k: tensor<4x1024xf32>, %v: tensor<1024x4xf32>) -> tensor<32x4xf32> {
  %s = "onnx.MatMul"(%q, %k) : (tensor<32x4xf32>, tensor<4x1024xf32>) -> tensor<32x1024xf32>
  %p = "onnx.Softmax"(%s) {axis = 1 : si64} : (tensor<32x1024xf32>) -> tensor<32x1024xf32>
  %o = "onnx.MatMul"(%p, %v) : (tensor<32x1024xf32>, tensor<1024x4xf32>) -> tensor<32x4xf32>
  onnx.Return %o : tensor<32x4xf32>
}

// Even when a query tile fits, assembling the public output must fit too.
// BUDGET-LABEL: func.func @large_public_result
// BUDGET-NOT: onnx.Slice
// BUDGET: onnx.Softmax
// BUDGET-SAME: tensor<64x32x1024xf32>
func.func @large_public_result(%q: tensor<64x32x4xf32>, %k: tensor<64x4x1024xf32>, %v: tensor<64x1024x256xf32>) -> tensor<64x32x256xf32> {
  %s = "onnx.MatMul"(%q, %k) : (tensor<64x32x4xf32>, tensor<64x4x1024xf32>) -> tensor<64x32x1024xf32>
  %p = "onnx.Softmax"(%s) {axis = -1 : si64} : (tensor<64x32x1024xf32>) -> tensor<64x32x1024xf32>
  %o = "onnx.MatMul"(%p, %v) : (tensor<64x32x1024xf32>, tensor<64x1024x256xf32>) -> tensor<64x32x256xf32>
  onnx.Return %o : tensor<64x32x256xf32>
}

// BUDGET-LABEL: func.func @empty_batch
// BUDGET-NOT: onnx.Slice
// BUDGET: onnx.Softmax
// BUDGET-SAME: tensor<0x32x1024xf32>
func.func @empty_batch(%q: tensor<0x32x4xf32>, %k: tensor<0x4x1024xf32>, %v: tensor<0x1024x4xf32>) -> tensor<0x32x4xf32> {
  %s = "onnx.MatMul"(%q, %k) : (tensor<0x32x4xf32>, tensor<0x4x1024xf32>) -> tensor<0x32x1024xf32>
  %p = "onnx.Softmax"(%s) {axis = -1 : si64} : (tensor<0x32x1024xf32>) -> tensor<0x32x1024xf32>
  %o = "onnx.MatMul"(%p, %v) : (tensor<0x32x1024xf32>, tensor<0x1024x4xf32>) -> tensor<0x32x4xf32>
  onnx.Return %o : tensor<0x32x4xf32>
}

// The key sequence is no longer independent when Softmax spans query rows.
// BUDGET-LABEL: func.func @queries
// BUDGET-NOT: onnx.Slice
// BUDGET: onnx.Softmax
// BUDGET-SAME: tensor<2x8x8xf32>
func.func @queries(%q: tensor<2x8x4xf32>, %k: tensor<2x4x8xf32>, %v: tensor<2x8x4xf32>) -> tensor<2x8x4xf32> {
  %s = "onnx.MatMul"(%q, %k) : (tensor<2x8x4xf32>, tensor<2x4x8xf32>) -> tensor<2x8x8xf32>
  %p = "onnx.Softmax"(%s) {axis = -2 : si64} : (tensor<2x8x8xf32>) -> tensor<2x8x8xf32>
  %o = "onnx.MatMul"(%p, %v) : (tensor<2x8x8xf32>, tensor<2x8x4xf32>) -> tensor<2x8x4xf32>
  onnx.Return %o : tensor<2x8x4xf32>
}
