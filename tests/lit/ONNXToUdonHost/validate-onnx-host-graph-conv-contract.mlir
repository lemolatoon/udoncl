// RUN: %vrc-opt --split-input-file --verify-diagnostics \
// RUN:   --udoncl-validate-onnx-host-graph %s

// Neither the Host nor the Device Conv adds a bias, splits the channels into
// groups or derives its padding from auto_pad, so graph validation rejects
// such a Conv instead of computing it without them.

// A bias input.
func.func private @__udon_onnx_conv_bias(tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>, tensor<8xf32>)
    -> tensor<1x8x8x8xf32>
    attributes {
      udon.onnx.operation = "Conv",
      udon.onnx.provider = "udondnnConvolutionForward"
    }

func.func @main_graph(
    %x: tensor<1x4x8x8xf32> {onnx.name = "x"},
    %w: tensor<8x4x3x3xf32> {onnx.name = "w"},
    %w2: tensor<8x2x3x3xf32> {onnx.name = "w2"},
    %b: tensor<8xf32> {onnx.name = "b"})
    -> (tensor<1x8x8x8xf32> {onnx.name = "y"}) {
  // expected-error @below {{ONNX Conv with a bias input is not supported}}
  %y = func.call @__udon_onnx_conv_bias(%x, %w, %b) {udon.onnx.attributes = {
      pads = array<i64: 1, 1, 1, 1>}}
      : (tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>, tensor<8xf32>) -> tensor<1x8x8x8xf32>
  return %y : tensor<1x8x8x8xf32>
}

// -----

// Two groups of channels.
func.func private @__udon_onnx_conv_group(tensor<1x4x8x8xf32>, tensor<8x2x3x3xf32>)
    -> tensor<1x8x8x8xf32>
    attributes {
      udon.onnx.operation = "Conv",
      udon.onnx.provider = "udondnnConvolutionForward"
    }

func.func @main_graph(
    %x: tensor<1x4x8x8xf32> {onnx.name = "x"},
    %w: tensor<8x4x3x3xf32> {onnx.name = "w"},
    %w2: tensor<8x2x3x3xf32> {onnx.name = "w2"},
    %b: tensor<8xf32> {onnx.name = "b"})
    -> (tensor<1x8x8x8xf32> {onnx.name = "y"}) {
  // expected-error @below {{ONNX Conv with group 2 is not supported}}
  %y = func.call @__udon_onnx_conv_group(%x, %w2) {udon.onnx.attributes = {
      group = 2 : si64, pads = array<i64: 1, 1, 1, 1>}}
      : (tensor<1x4x8x8xf32>, tensor<8x2x3x3xf32>) -> tensor<1x8x8x8xf32>
  return %y : tensor<1x8x8x8xf32>
}

// -----

// Padding the Conv derives from auto_pad.
func.func private @__udon_onnx_conv_same_padding(tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>)
    -> tensor<1x8x8x8xf32>
    attributes {
      udon.onnx.operation = "Conv",
      udon.onnx.provider = "udondnnConvolutionForward"
    }

func.func @main_graph(
    %x: tensor<1x4x8x8xf32> {onnx.name = "x"},
    %w: tensor<8x4x3x3xf32> {onnx.name = "w"},
    %w2: tensor<8x2x3x3xf32> {onnx.name = "w2"},
    %b: tensor<8xf32> {onnx.name = "b"})
    -> (tensor<1x8x8x8xf32> {onnx.name = "y"}) {
  // expected-error @below {{ONNX Conv with auto_pad SAME_UPPER is not supported}}
  %y = func.call @__udon_onnx_conv_same_padding(%x, %w) {udon.onnx.attributes = {
      auto_pad = "SAME_UPPER", kernel_shape = array<i64: 3, 3>}}
      : (tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>) -> tensor<1x8x8x8xf32>
  return %y : tensor<1x8x8x8xf32>
}

// -----

// The same Conv without a bias input (an absent optional input), with
// group 1 and explicit or VALID padding validates.
func.func private @__udon_onnx_conv_supported(
    tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>, none) -> tensor<1x8x6x6xf32>
    attributes {
      udon.onnx.operation = "Conv",
      udon.onnx.provider = "udondnnConvolutionForward"
    }

func.func @main_graph(
    %x: tensor<1x4x8x8xf32> {onnx.name = "x"},
    %w: tensor<8x4x3x3xf32> {onnx.name = "w"})
    -> (tensor<1x8x6x6xf32> {onnx.name = "y"}) {
  %none = builtin.unrealized_conversion_cast to none
  %y = func.call @__udon_onnx_conv_supported(%x, %w, %none) {udon.onnx.attributes = {
      auto_pad = "VALID", group = 1 : si64}}
      : (tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>, none) -> tensor<1x8x6x6xf32>
  return %y : tensor<1x8x6x6xf32>
}
