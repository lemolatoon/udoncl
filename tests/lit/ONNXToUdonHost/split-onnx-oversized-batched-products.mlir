// RUN: %vrc-opt --udoncl-split-onnx-oversized-batched-products %s | %FileCheck %s

// A batched MatMul whose product exceeds one Device buffer (8192 x 8192
// words), read by a chain of operations that treat its leading (batch)
// axes independently and ending in a MatMul whose result fits, is computed
// in chunks of its flattened leading axes. Every operand that varies along
// those axes is reshaped to [batches, ...] and sliced per chunk; one that
// broadcasts along them is shared. The chunk results are concatenated and
// reshaped back, two at a time (the Device Concat takes two operands).
// Attention scores [2, 8, 4096, 4096] (268435456 words)
// become four chunks of four (batch, head) pairs of 16777216 words each.

module {
  // CHECK-LABEL: func.func @attention
  // CHECK: %[[Q:.*]] = "onnx.Reshape"(%arg0, %{{.*}}) {{.*}} -> tensor<16x4096x4xf32>
  // CHECK: %[[K:.*]] = "onnx.Reshape"(%arg1, %{{.*}}) {{.*}} -> tensor<16x4x4096xf32>
  // CHECK: %[[V:.*]] = "onnx.Reshape"(%arg2, %{{.*}}) {{.*}} -> tensor<16x4096x4xf32>
  // CHECK: %[[Q0:.*]] = "onnx.Slice"(%[[Q]], {{.*}}) : (tensor<16x4096x4xf32>, {{.*}}) -> tensor<4x4096x4xf32>
  // CHECK: %[[K0:.*]] = "onnx.Slice"(%[[K]], {{.*}}) : (tensor<16x4x4096xf32>, {{.*}}) -> tensor<4x4x4096xf32>
  // CHECK: %[[S0:.*]] = "onnx.MatMul"(%[[Q0]], %[[K0]]) : (tensor<4x4096x4xf32>, tensor<4x4x4096xf32>) -> tensor<4x4096x4096xf32>
  // CHECK: %[[M0:.*]] = "onnx.Mul"(%[[S0]], %{{.*}}) : (tensor<4x4096x4096xf32>, tensor<1xf32>) -> tensor<4x4096x4096xf32>
  // CHECK: %[[P0:.*]] = "onnx.Softmax"(%[[M0]]) <{axis = -1 : si64}> : (tensor<4x4096x4096xf32>) -> tensor<4x4096x4096xf32>
  // CHECK: %[[V0:.*]] = "onnx.Slice"(%[[V]], {{.*}}) -> tensor<4x4096x4xf32>
  // CHECK: %[[O0:.*]] = "onnx.MatMul"(%[[P0]], %[[V0]]) : (tensor<4x4096x4096xf32>, tensor<4x4096x4xf32>) -> tensor<4x4096x4xf32>
  // CHECK-COUNT-3: "onnx.MatMul"({{.*}}) : (tensor<4x4096x4096xf32>, tensor<4x4096x4xf32>) -> tensor<4x4096x4xf32>
  // CHECK: %[[C1:.*]] = "onnx.Concat"(%[[O0]], %{{.*}}) <{axis = 0 : si64}> : (tensor<4x4096x4xf32>, tensor<4x4096x4xf32>) -> tensor<8x4096x4xf32>
  // CHECK: %[[C2:.*]] = "onnx.Concat"(%[[C1]], %{{.*}}) <{axis = 0 : si64}> : (tensor<8x4096x4xf32>, tensor<4x4096x4xf32>) -> tensor<12x4096x4xf32>
  // CHECK: %[[C:.*]] = "onnx.Concat"(%[[C2]], %{{.*}}) <{axis = 0 : si64}> : (tensor<12x4096x4xf32>, tensor<4x4096x4xf32>) -> tensor<16x4096x4xf32>
  // CHECK: %[[Y:.*]] = "onnx.Reshape"(%[[C]], %{{.*}}) {{.*}} -> tensor<2x8x4096x4xf32>
  // CHECK: onnx.Return %[[Y]]
  func.func @attention(%q: tensor<2x8x4096x4xf32>, %k: tensor<2x8x4x4096xf32>, %v: tensor<2x8x4096x4xf32>) -> tensor<2x8x4096x4xf32> {
    %scale = onnx.Constant dense<0.5> : tensor<1xf32>
    %s = "onnx.MatMul"(%q, %k) : (tensor<2x8x4096x4xf32>, tensor<2x8x4x4096xf32>) -> tensor<2x8x4096x4096xf32>
    %m = "onnx.Mul"(%s, %scale) : (tensor<2x8x4096x4096xf32>, tensor<1xf32>) -> tensor<2x8x4096x4096xf32>
    %p = "onnx.Softmax"(%m) {axis = -1 : si64} : (tensor<2x8x4096x4096xf32>) -> tensor<2x8x4096x4096xf32>
    %o = "onnx.MatMul"(%p, %v) : (tensor<2x8x4096x4096xf32>, tensor<2x8x4096x4xf32>) -> tensor<2x8x4096x4xf32>
    onnx.Return %o : tensor<2x8x4096x4xf32>
  }

  // A product that fits stays whole.
  // CHECK-LABEL: func.func @fits
  // CHECK-NOT: onnx.Slice
  // CHECK: "onnx.MatMul"(%arg0, %arg1) : (tensor<2x8x1024x4xf32>, tensor<2x8x4x1024xf32>) -> tensor<2x8x1024x1024xf32>
  func.func @fits(%q: tensor<2x8x1024x4xf32>, %k: tensor<2x8x4x1024xf32>, %v: tensor<2x8x1024x4xf32>) -> tensor<2x8x1024x4xf32> {
    %s = "onnx.MatMul"(%q, %k) : (tensor<2x8x1024x4xf32>, tensor<2x8x4x1024xf32>) -> tensor<2x8x1024x1024xf32>
    %p = "onnx.Softmax"(%s) {axis = -1 : si64} : (tensor<2x8x1024x1024xf32>) -> tensor<2x8x1024x1024xf32>
    %o = "onnx.MatMul"(%p, %v) : (tensor<2x8x1024x1024xf32>, tensor<2x8x1024x4xf32>) -> tensor<2x8x1024x4xf32>
    onnx.Return %o : tensor<2x8x1024x4xf32>
  }

  // A Softmax over a leading axis mixes the batches: nothing is split.
  // CHECK-LABEL: func.func @mixes_batches
  // CHECK-NOT: onnx.Slice
  // CHECK: "onnx.Softmax"(%{{.*}}) <{axis = 1 : si64}>
  func.func @mixes_batches(%q: tensor<2x8x4096x4xf32>, %k: tensor<2x8x4x4096xf32>, %v: tensor<2x8x4096x4xf32>) -> tensor<2x8x4096x4xf32> {
    %s = "onnx.MatMul"(%q, %k) : (tensor<2x8x4096x4xf32>, tensor<2x8x4x4096xf32>) -> tensor<2x8x4096x4096xf32>
    %p = "onnx.Softmax"(%s) {axis = 1 : si64} : (tensor<2x8x4096x4096xf32>) -> tensor<2x8x4096x4096xf32>
    %o = "onnx.MatMul"(%p, %v) : (tensor<2x8x4096x4096xf32>, tensor<2x8x4096x4xf32>) -> tensor<2x8x4096x4xf32>
    onnx.Return %o : tensor<2x8x4096x4xf32>
  }

  // The oversized product is also a graph result: it must exist whole.
  // CHECK-LABEL: func.func @escapes
  // CHECK-NOT: onnx.Slice
  func.func @escapes(%q: tensor<2x8x4096x4xf32>, %k: tensor<2x8x4x4096xf32>, %v: tensor<2x8x4096x4xf32>) -> (tensor<2x8x4096x4xf32>, tensor<2x8x4096x4096xf32>) {
    %s = "onnx.MatMul"(%q, %k) : (tensor<2x8x4096x4xf32>, tensor<2x8x4x4096xf32>) -> tensor<2x8x4096x4096xf32>
    %p = "onnx.Softmax"(%s) {axis = -1 : si64} : (tensor<2x8x4096x4096xf32>) -> tensor<2x8x4096x4096xf32>
    %o = "onnx.MatMul"(%p, %v) : (tensor<2x8x4096x4096xf32>, tensor<2x8x4096x4xf32>) -> tensor<2x8x4096x4xf32>
    onnx.Return %o, %p : tensor<2x8x4096x4xf32>, tensor<2x8x4096x4096xf32>
  }
}
