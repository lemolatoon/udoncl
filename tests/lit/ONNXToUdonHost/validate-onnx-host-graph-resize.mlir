// RUN: %vrc-opt --split-input-file --verify-diagnostics --udoncl-validate-onnx-host-graph %s

// Graph validation rejects every Resize the Device does not compute: modes
// other than nearest, antialias, tf_crop_and_resize, and a nearest mapping
// (evaluated at compile time from the coordinate transformation and the
// rounding) that is no integer up- or downsampling of every axis.

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_resize(tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
    attributes {udon.onnx.operation = "Resize", udon.onnx.provider = "udonatenUpsampleNearest"}
func.func private @__static_scales() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 0 : i64, data = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>}}
func.func @main_graph(%x: tensor<1x2x4x4xf32> {onnx.name = "x"}) -> (tensor<1x2x8x8xf32> {onnx.name = "y"}) {
  %none = builtin.unrealized_conversion_cast to none
  %scales = func.call @__static_scales() : () -> tensor<4xf32>
  // expected-error @below {{ONNX Resize with mode linear is not supported}}
  %y = func.call @__udon_onnx_resize(%x, %none, %scales, %none) {udon.onnx.attributes = {coordinate_transformation_mode = "asymmetric", mode = "linear"}}
      : (tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_resize(tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
    attributes {udon.onnx.operation = "Resize", udon.onnx.provider = "udonatenUpsampleNearest"}
func.func private @__static_scales() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 0 : i64, data = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>}}
func.func @main_graph(%x: tensor<1x2x4x4xf32> {onnx.name = "x"}) -> (tensor<1x2x8x8xf32> {onnx.name = "y"}) {
  %none = builtin.unrealized_conversion_cast to none
  %scales = func.call @__static_scales() : () -> tensor<4xf32>
  // expected-error @below {{ONNX Resize whose nearest mapping is not an integer up- or downsampling is not supported}}
  %y = func.call @__udon_onnx_resize(%x, %none, %scales, %none) {udon.onnx.attributes = {coordinate_transformation_mode = "align_corners", mode = "nearest", nearest_mode = "floor"}}
      : (tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_resize(tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
    attributes {udon.onnx.operation = "Resize", udon.onnx.provider = "udonatenUpsampleNearest"}
func.func private @__static_scales() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 0 : i64, data = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>}}
func.func @main_graph(%x: tensor<1x2x4x4xf32> {onnx.name = "x"}) -> (tensor<1x2x8x8xf32> {onnx.name = "y"}) {
  %none = builtin.unrealized_conversion_cast to none
  %scales = func.call @__static_scales() : () -> tensor<4xf32>
  // expected-error @below {{ONNX Resize with tf_crop_and_resize is not supported}}
  %y = func.call @__udon_onnx_resize(%x, %none, %scales, %none) {udon.onnx.attributes = {coordinate_transformation_mode = "tf_crop_and_resize", mode = "nearest"}}
      : (tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_resize(tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
    attributes {udon.onnx.operation = "Resize", udon.onnx.provider = "udonatenUpsampleNearest"}
func.func private @__static_scales() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 0 : i64, data = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>}}
func.func @main_graph(%x: tensor<1x2x4x4xf32> {onnx.name = "x"}) -> (tensor<1x2x8x8xf32> {onnx.name = "y"}) {
  %none = builtin.unrealized_conversion_cast to none
  %scales = func.call @__static_scales() : () -> tensor<4xf32>
  // expected-error @below {{ONNX Resize with antialias is not supported}}
  %y = func.call @__udon_onnx_resize(%x, %none, %scales, %none) {udon.onnx.attributes = {antialias = 1 : si64, mode = "nearest"}}
      : (tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
  return %y : tensor<1x2x8x8xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_resize(tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x6x6xf32>
    attributes {udon.onnx.operation = "Resize", udon.onnx.provider = "udonatenUpsampleNearest"}
func.func private @__static_scales() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 0 : i64, data = dense<[1.0, 1.0, 1.5, 1.5]> : tensor<4xf32>}}
func.func @main_graph(%x: tensor<1x2x4x4xf32> {onnx.name = "x"}) -> (tensor<1x2x6x6xf32> {onnx.name = "y"}) {
  %none = builtin.unrealized_conversion_cast to none
  %scales = func.call @__static_scales() : () -> tensor<4xf32>
  // expected-error @below {{ONNX Resize whose nearest mapping is not an integer up- or downsampling is not supported}}
  %y = func.call @__udon_onnx_resize(%x, %none, %scales, %none) {udon.onnx.attributes = {coordinate_transformation_mode = "asymmetric", mode = "nearest", nearest_mode = "floor"}}
      : (tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x6x6xf32>
  return %y : tensor<1x2x6x6xf32>
}
