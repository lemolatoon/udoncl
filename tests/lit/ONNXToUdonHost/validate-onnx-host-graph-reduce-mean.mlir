// RUN: %vrc-opt --split-input-file --verify-diagnostics --udoncl-validate-onnx-host-graph %s

// Graph validation rejects a ReduceMean outside the Device contract: a
// repeated axis, an axis outside the input, and opset 18 axes computed at
// run time. It also rejects reductions longer than the supported Device loop.

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_mean(tensor<3x4xf32>) -> tensor<3x1xf32>
    attributes {udon.onnx.operation = "ReduceMeanV13", udon.onnx.provider = "udonatenMean"}
func.func @main_graph(%x: tensor<3x4xf32> {onnx.name = "x"}) -> (tensor<3x1xf32> {onnx.name = "y"}) {
  // expected-error @below {{ONNX ReduceMean repeats axis 1}}
  %y = func.call @__udon_onnx_mean(%x) {udon.onnx.attributes = {axes = [1, -1], keepdims = 1 : si64}}
      : (tensor<3x4xf32>) -> tensor<3x1xf32>
  return %y : tensor<3x1xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_mean(tensor<3x4xf32>) -> tensor<3x1xf32>
    attributes {udon.onnx.operation = "ReduceMeanV13", udon.onnx.provider = "udonatenMean"}
func.func @main_graph(%x: tensor<3x4xf32> {onnx.name = "x"}) -> (tensor<3x1xf32> {onnx.name = "y"}) {
  // expected-error @below {{ONNX ReduceMean axis 2 is outside its input}}
  %y = func.call @__udon_onnx_mean(%x) {udon.onnx.attributes = {axes = [2], keepdims = 1 : si64}}
      : (tensor<3x4xf32>) -> tensor<3x1xf32>
  return %y : tensor<3x1xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_mean(tensor<3x4xf32>, tensor<1xi64>) -> tensor<3x1xf32>
    attributes {udon.onnx.operation = "ReduceMean", udon.onnx.provider = "udonatenMean"}
func.func @main_graph(%x: tensor<3x4xf32> {onnx.name = "x"}, %axes: tensor<1xi64> {onnx.name = "axes"}) -> (tensor<3x1xf32> {onnx.name = "y"}) {
  // expected-error @below {{ONNX ReduceMean needs constant axes}}
  %y = func.call @__udon_onnx_mean(%x, %axes) {udon.onnx.attributes = {keepdims = 1 : si64}}
      : (tensor<3x4xf32>, tensor<1xi64>) -> tensor<3x1xf32>
  return %y : tensor<3x1xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_mean(tensor<1x262144xf32>) -> tensor<1x1xf32>
    attributes {udon.onnx.operation = "ReduceMeanV13", udon.onnx.provider = "udonatenMean"}
func.func @main_graph(%x: tensor<1x262144xf32> {onnx.name = "x"}) -> (tensor<1x1xf32> {onnx.name = "y"}) {
  // expected-error @below {{ONNX ReduceMean of 262144 elements per output is beyond the Device reduction loop}}
  %y = func.call @__udon_onnx_mean(%x) {udon.onnx.attributes = {axes = [1], keepdims = 1 : si64}}
      : (tensor<1x262144xf32>) -> tensor<1x1xf32>
  return %y : tensor<1x1xf32>
}
