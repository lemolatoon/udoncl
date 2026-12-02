// RUN: %vrc-opt --split-input-file --udoncl-validate-onnx-host-graph \
// RUN:   --udoncl-plan-onnx-host-graph %s | %FileCheck %s

// udondnn_large_convolution_forward addresses 16384 words of its input and
// filter, launches 16384 output words and sums at most 256 products per
// output. A Conv beyond any of them is not planned on the Device, so the
// graph is not a Device graph; within all of them it is.

// 512 input, 288 filter and 512 output words, 36 products per output.
// CHECK: udoncl.onnx_host_plan = {
// CHECK-SAME: device_graph = true
// CHECK: call @__udon_onnx_conv_within_limits(

func.func private @__udon_onnx_conv_within_limits(
    tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>) -> tensor<1x8x8x8xf32>
    attributes {
      udon.onnx.operation = "Conv",
      udon.onnx.provider = "udondnnConvolutionForward"
    }

func.func @main_graph(
    %x: tensor<1x4x8x8xf32> {onnx.name = "x"},
    %w: tensor<8x4x3x3xf32> {onnx.name = "w"})
    -> (tensor<1x8x8x8xf32> {onnx.name = "y"}) {
  %y = func.call @__udon_onnx_conv_within_limits(%x, %w) {udon.onnx.attributes = {
      pads = array<i64: 1, 1, 1, 1>, strides = array<i64: 1, 1>}}
      : (tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>) -> tensor<1x8x8x8xf32>
  return %y : tensor<1x8x8x8xf32>
}

// -----

// 20000 input words.
// CHECK: udoncl.onnx_host_plan = {
// CHECK-SAME: device_graph = false
// CHECK: call @__udon_onnx_conv_input_words(

func.func private @__udon_onnx_conv_input_words(
    tensor<1x2x100x100xf32>, tensor<1x2x3x3xf32>) -> tensor<1x1x50x50xf32>
    attributes {
      udon.onnx.operation = "Conv",
      udon.onnx.provider = "udondnnConvolutionForward"
    }

func.func @main_graph(
    %x: tensor<1x2x100x100xf32> {onnx.name = "x"},
    %w: tensor<1x2x3x3xf32> {onnx.name = "w"})
    -> (tensor<1x1x50x50xf32> {onnx.name = "y"}) {
  %y = func.call @__udon_onnx_conv_input_words(%x, %w) {udon.onnx.attributes = {
      pads = array<i64: 1, 1, 1, 1>, strides = array<i64: 2, 2>}}
      : (tensor<1x2x100x100xf32>, tensor<1x2x3x3xf32>) -> tensor<1x1x50x50xf32>
  return %y : tensor<1x1x50x50xf32>
}

// -----

// 18432 filter words.
// CHECK: udoncl.onnx_host_plan = {
// CHECK-SAME: device_graph = false
// CHECK: call @__udon_onnx_conv_filter_words(

func.func private @__udon_onnx_conv_filter_words(
    tensor<1x16x4x4xf32>, tensor<128x16x3x3xf32>) -> tensor<1x128x4x4xf32>
    attributes {
      udon.onnx.operation = "Conv",
      udon.onnx.provider = "udondnnConvolutionForward"
    }

func.func @main_graph(
    %x: tensor<1x16x4x4xf32> {onnx.name = "x"},
    %w: tensor<128x16x3x3xf32> {onnx.name = "w"})
    -> (tensor<1x128x4x4xf32> {onnx.name = "y"}) {
  %y = func.call @__udon_onnx_conv_filter_words(%x, %w) {udon.onnx.attributes = {
      pads = array<i64: 1, 1, 1, 1>, strides = array<i64: 1, 1>}}
      : (tensor<1x16x4x4xf32>, tensor<128x16x3x3xf32>) -> tensor<1x128x4x4xf32>
  return %y : tensor<1x128x4x4xf32>
}

// -----

// 32768 output words.
// CHECK: udoncl.onnx_host_plan = {
// CHECK-SAME: device_graph = false
// CHECK: call @__udon_onnx_conv_output_words(

func.func private @__udon_onnx_conv_output_words(
    tensor<1x1x64x64xf32>, tensor<8x1x3x3xf32>) -> tensor<1x8x64x64xf32>
    attributes {
      udon.onnx.operation = "Conv",
      udon.onnx.provider = "udondnnConvolutionForward"
    }

func.func @main_graph(
    %x: tensor<1x1x64x64xf32> {onnx.name = "x"},
    %w: tensor<8x1x3x3xf32> {onnx.name = "w"})
    -> (tensor<1x8x64x64xf32> {onnx.name = "y"}) {
  %y = func.call @__udon_onnx_conv_output_words(%x, %w) {udon.onnx.attributes = {
      pads = array<i64: 1, 1, 1, 1>, strides = array<i64: 1, 1>}}
      : (tensor<1x1x64x64xf32>, tensor<8x1x3x3xf32>) -> tensor<1x8x64x64xf32>
  return %y : tensor<1x8x64x64xf32>
}

// -----

// 288 products per output.
// CHECK: udoncl.onnx_host_plan = {
// CHECK-SAME: device_graph = false
// CHECK: call @__udon_onnx_conv_reduction(

func.func private @__udon_onnx_conv_reduction(
    tensor<1x32x6x6xf32>, tensor<2x32x3x3xf32>) -> tensor<1x2x6x6xf32>
    attributes {
      udon.onnx.operation = "Conv",
      udon.onnx.provider = "udondnnConvolutionForward"
    }

func.func @main_graph(
    %x: tensor<1x32x6x6xf32> {onnx.name = "x"},
    %w: tensor<2x32x3x3xf32> {onnx.name = "w"})
    -> (tensor<1x2x6x6xf32> {onnx.name = "y"}) {
  %y = func.call @__udon_onnx_conv_reduction(%x, %w) {udon.onnx.attributes = {
      pads = array<i64: 1, 1, 1, 1>, strides = array<i64: 1, 1>}}
      : (tensor<1x32x6x6xf32>, tensor<2x32x3x3xf32>) -> tensor<1x2x6x6xf32>
  return %y : tensor<1x2x6x6xf32>
}
