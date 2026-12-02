// RUN: %vrc-opt --split-input-file --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --split-input-file --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --split-input-file --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// A LayerNormalization runs as a synthesized kernel (UdonATen layer norm).
// Rows of 64 run in one pass: every fragment folds its row twice, for the
// mean and the squared deviations from it. Rows of 262144 elements, more
// than one counted loop folds, run in two passes: a statistics pass writes
// the sum and the squared deviations of every chunk of a row to the
// operator scratch, and the elementwise pass combines the chunks of its row.
// The scale and bias broadcast to the input.

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_layernormalization(tensor<2x64xf32>, tensor<64xf32>, tensor<64xf32>) -> tensor<2x64xf32>
    attributes {udon.onnx.operation = "LayerNormalization", udon.onnx.provider = "udonatenLayerNorm"}
func.func @main_graph(%x: tensor<2x64xf32> {onnx.name = "x"}, %scale: tensor<64xf32> {onnx.name = "scale"},
                      %bias: tensor<64xf32> {onnx.name = "bias"}) -> (tensor<2x64xf32> {onnx.name = "y"}) {
  %y = func.call @__udon_onnx_layernormalization(%x, %scale, %bias) {udon.onnx.attributes = {axis = -1 : si64, epsilon = 9.99999974E-6 : f32}}
      : (tensor<2x64xf32>, tensor<64xf32>, tensor<64xf32>) -> tensor<2x64xf32>
  return %y : tensor<2x64xf32>
}

// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<128xf32>, %{{.*}}: memref<64xf32>, %{{.*}}: memref<64xf32>, %{{.*}}: memref<8192xf32>) kernel
// CHECK: scf.while
// CHECK: scf.while
// CHECK: math.sqrt
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_layernormalization(tensor<1x4x262144xf32>, tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<1x4x262144xf32>
    attributes {udon.onnx.operation = "LayerNormalization", udon.onnx.provider = "udonatenLayerNorm"}
func.func @main_graph(%x: tensor<1x4x262144xf32> {onnx.name = "x"}, %scale: tensor<4x1xf32> {onnx.name = "scale"},
                      %bias: tensor<4x1xf32> {onnx.name = "bias"}) -> (tensor<1x4x262144xf32> {onnx.name = "y"}) {
  %y = func.call @__udon_onnx_layernormalization(%x, %scale, %bias) {udon.onnx.attributes = {axis = 2 : si64, epsilon = 9.99999997E-7 : f32}}
      : (tensor<1x4x262144xf32>, tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<1x4x262144xf32>
  return %y : tensor<1x4x262144xf32>
}

// Two chunks of 131072 elements per row: 16 statistics words.
// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(
// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_1(
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<1048576xf32>, %{{.*}}: memref<8192xf32>) kernel
// CHECK: arith.cmpi ult, %{{.*}}, %c16_i32
// CHECK: gpu.func @udononnx_fused_1(%{{.*}}: memref<1048576xf32>, %{{.*}}: memref<4xf32>, %{{.*}}: memref<4xf32>, %{{.*}}: memref<8192xf32>, %{{.*}}: memref<1048576xf32>) kernel
// CHECK: math.sqrt
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven
// PROVEN: gpu.func @udononnx_fused_1
// PROVEN-SAME: vrc.gather_proven
