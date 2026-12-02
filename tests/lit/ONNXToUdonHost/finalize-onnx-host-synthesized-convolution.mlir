// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph %s | %FileCheck %s --check-prefix=PLAN
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// A Conv beyond the library convolution kernel (25600 input words, more
// than the 16384 it addresses, and asymmetric padding, which it does not
// take) runs as a synthesized kernel: one fragment per output word sums
// input times filter over the 16 x 3 x 3 taps in one counted loop and skips
// the taps in the padding. The Sigmoid that produces the input fuses into
// it, and every Load is proven inside its buffer.

module {
  func.func private @clEnqueueMarkerWithWaitList(
      !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32

  func.func private @__udon_onnx_sigmoid(
      tensor<1x16x40x40xf32>) -> tensor<1x16x40x40xf32>
      attributes {
        udon.onnx.operation = "Sigmoid",
        udon.onnx.provider = "udonatenSigmoid"
      }
  func.func private @__udon_onnx_conv(
      tensor<1x16x40x40xf32>, tensor<8x16x3x3xf32>) -> tensor<1x8x20x41xf32>
      attributes {
        udon.onnx.operation = "Conv",
        udon.onnx.provider = "udondnnConvolutionForward"
      }

  func.func @main_graph(
      %x: tensor<1x16x40x40xf32> {onnx.name = "x"},
      %w: tensor<8x16x3x3xf32> {onnx.name = "w"})
      -> (tensor<1x8x20x41xf32> {onnx.name = "y"}) {
    %s = func.call @__udon_onnx_sigmoid(%x)
        : (tensor<1x16x40x40xf32>) -> tensor<1x16x40x40xf32>
    %y = func.call @__udon_onnx_conv(%s, %w) {udon.onnx.attributes = {
        pads = [1, 2, 0, 1], strides = [2, 1]}}
        : (tensor<1x16x40x40xf32>, tensor<8x16x3x3xf32>)
        -> tensor<1x8x20x41xf32>
    return %y : tensor<1x8x20x41xf32>
  }
}

// PLAN: udoncl.onnx_host_plan = {
// PLAN-SAME: device_fusion_roots = array<i64: 1, 1>
// PLAN-SAME: device_graph = true

// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(%{{.*}}, %{{.*}}, %{{.*}})
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<25600xf32>, %{{.*}}: memref<1152xf32>, %{{.*}}: memref<8192xf32>) kernel
// CHECK: scf.while
// CHECK: arith.cmpi ult, %{{.*}}, %c144_i32
// CHECK: math.exp
// CHECK: arith.mulf
// CHECK: arith.addf
// CHECK: arith.select
// CHECK: func.func private @__vrc_opencl_dispatch_udononnx_fused_0(i32, i32, i32) -> i32

// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven
