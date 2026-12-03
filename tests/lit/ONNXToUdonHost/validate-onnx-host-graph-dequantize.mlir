// RUN: %vrc-opt --split-input-file --verify-diagnostics --udoncl-validate-onnx-host-graph %s

// Graph validation rejects every DequantizeLinear the Device does not
// compute: blocks whose scale does not have one element per block, values
// that are not a constant int8 or uint8 tensor, a scale that is not f32
// with one element or one per index of the axis, and a zero point that
// does not match the values and scale.

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_dq(tensor<4x3xi8>, tensor<4xf32>) -> tensor<4x3xf32>
    attributes {udon.onnx.operation = "DequantizeLinear", udon.onnx.provider = "udonatenDequantize"}
func.func private @__static_q() -> tensor<4x3xi8>
    attributes {udoncl.static_tensor = {byte_length = 12 : i64, id = 0 : i64}}
func.func private @__static_scale() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 1 : i64}}
func.func @main_graph(%x: tensor<1xf32> {onnx.name = "x"}) -> (tensor<4x3xf32> {onnx.name = "y"}) {
  %q = func.call @__static_q() : () -> tensor<4x3xi8>
  %scale = func.call @__static_scale() : () -> tensor<4xf32>
  // expected-error @below {{ONNX DequantizeLinear scale must have one element per block along its axis}}
  %y = func.call @__udon_onnx_dq(%q, %scale) {udon.onnx.attributes = {axis = 0 : si64, block_size = 2 : si64}}
      : (tensor<4x3xi8>, tensor<4xf32>) -> tensor<4x3xf32>
  return %y : tensor<4x3xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_dq(tensor<4x3xi32>, tensor<4xf32>) -> tensor<4x3xf32>
    attributes {udon.onnx.operation = "DequantizeLinear", udon.onnx.provider = "udonatenDequantize"}
func.func private @__static_q() -> tensor<4x3xi32>
    attributes {udoncl.static_tensor = {byte_length = 48 : i64, id = 0 : i64}}
func.func private @__static_scale() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 1 : i64}}
func.func @main_graph(%x: tensor<1xf32> {onnx.name = "x"}) -> (tensor<4x3xf32> {onnx.name = "y"}) {
  %q = func.call @__static_q() : () -> tensor<4x3xi32>
  %scale = func.call @__static_scale() : () -> tensor<4xf32>
  // expected-error @below {{ONNX DequantizeLinear of int32 values is not supported}}
  %y = func.call @__udon_onnx_dq(%q, %scale) {udon.onnx.attributes = {axis = 0 : si64}}
      : (tensor<4x3xi32>, tensor<4xf32>) -> tensor<4x3xf32>
  return %y : tensor<4x3xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_dq(tensor<4x3xi8>, tensor<4xf16>) -> tensor<4x3xf32>
    attributes {udon.onnx.operation = "DequantizeLinear", udon.onnx.provider = "udonatenDequantize"}
func.func private @__static_q() -> tensor<4x3xi8>
    attributes {udoncl.static_tensor = {byte_length = 12 : i64, id = 0 : i64}}
func.func private @__static_scale() -> tensor<4xf16>
    attributes {udoncl.static_tensor = {byte_length = 8 : i64, id = 1 : i64}}
func.func @main_graph(%x: tensor<1xf32> {onnx.name = "x"}) -> (tensor<4x3xf32> {onnx.name = "y"}) {
  %q = func.call @__static_q() : () -> tensor<4x3xi8>
  %scale = func.call @__static_scale() : () -> tensor<4xf16>
  // expected-error @below {{ONNX DequantizeLinear with a float16 scale is not supported}}
  %y = func.call @__udon_onnx_dq(%q, %scale) {udon.onnx.attributes = {axis = 0 : si64}}
      : (tensor<4x3xi8>, tensor<4xf16>) -> tensor<4x3xf32>
  return %y : tensor<4x3xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_dq(tensor<4x3xi8>, tensor<4xf32>) -> tensor<4x3xf32>
    attributes {udon.onnx.operation = "DequantizeLinear", udon.onnx.provider = "udonatenDequantize"}
func.func private @__static_scale() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 1 : i64}}
func.func @main_graph(%q: tensor<4x3xi8> {onnx.name = "q"}) -> (tensor<4x3xf32> {onnx.name = "y"}) {
  %scale = func.call @__static_scale() : () -> tensor<4xf32>
  // expected-error @below {{ONNX DequantizeLinear of values that are not a constant is not supported}}
  %y = func.call @__udon_onnx_dq(%q, %scale) {udon.onnx.attributes = {axis = 0 : si64}}
      : (tensor<4x3xi8>, tensor<4xf32>) -> tensor<4x3xf32>
  return %y : tensor<4x3xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_dq(tensor<4x3xi8>, tensor<3xf32>) -> tensor<4x3xf32>
    attributes {udon.onnx.operation = "DequantizeLinear", udon.onnx.provider = "udonatenDequantize"}
func.func private @__static_q() -> tensor<4x3xi8>
    attributes {udoncl.static_tensor = {byte_length = 12 : i64, id = 0 : i64}}
func.func private @__static_scale() -> tensor<3xf32>
    attributes {udoncl.static_tensor = {byte_length = 12 : i64, id = 1 : i64}}
func.func @main_graph(%x: tensor<1xf32> {onnx.name = "x"}) -> (tensor<4x3xf32> {onnx.name = "y"}) {
  %q = func.call @__static_q() : () -> tensor<4x3xi8>
  %scale = func.call @__static_scale() : () -> tensor<3xf32>
  // expected-error @below {{ONNX DequantizeLinear scale must have one element or one per index of its axis}}
  %y = func.call @__udon_onnx_dq(%q, %scale) {udon.onnx.attributes = {axis = 0 : si64}}
      : (tensor<4x3xi8>, tensor<3xf32>) -> tensor<4x3xf32>
  return %y : tensor<4x3xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_dq(tensor<4x3xi8>, tensor<4xf32>) -> tensor<4x3xf32>
    attributes {udon.onnx.operation = "DequantizeLinear", udon.onnx.provider = "udonatenDequantize"}
func.func private @__static_q() -> tensor<4x3xi8>
    attributes {udoncl.static_tensor = {byte_length = 12 : i64, id = 0 : i64}}
func.func private @__static_scale() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 1 : i64}}
func.func @main_graph(%x: tensor<1xf32> {onnx.name = "x"}) -> (tensor<4x3xf32> {onnx.name = "y"}) {
  %q = func.call @__static_q() : () -> tensor<4x3xi8>
  %scale = func.call @__static_scale() : () -> tensor<4xf32>
  // expected-error @below {{ONNX DequantizeLinear axis 2 is outside its input}}
  %y = func.call @__udon_onnx_dq(%q, %scale) {udon.onnx.attributes = {axis = 2 : si64}}
      : (tensor<4x3xi8>, tensor<4xf32>) -> tensor<4x3xf32>
  return %y : tensor<4x3xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_dq(tensor<4x3xi8>, tensor<4xf32>, tensor<4xi32>) -> tensor<4x3xf32>
    attributes {udon.onnx.operation = "DequantizeLinear", udon.onnx.provider = "udonatenDequantize"}
func.func private @__static_q() -> tensor<4x3xi8>
    attributes {udoncl.static_tensor = {byte_length = 12 : i64, id = 0 : i64}}
func.func private @__static_scale() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 1 : i64}}
func.func private @__static_zero() -> tensor<4xi32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 2 : i64}}
func.func @main_graph(%x: tensor<1xf32> {onnx.name = "x"}) -> (tensor<4x3xf32> {onnx.name = "y"}) {
  %q = func.call @__static_q() : () -> tensor<4x3xi8>
  %scale = func.call @__static_scale() : () -> tensor<4xf32>
  %zero = func.call @__static_zero() : () -> tensor<4xi32>
  // expected-error @below {{ONNX DequantizeLinear zero point must have the type of its values}}
  %y = func.call @__udon_onnx_dq(%q, %scale, %zero) {udon.onnx.attributes = {axis = 0 : si64}}
      : (tensor<4x3xi8>, tensor<4xf32>, tensor<4xi32>) -> tensor<4x3xf32>
  return %y : tensor<4x3xf32>
}

// -----

func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
func.func private @__udon_onnx_dq(tensor<4x3xi8>, tensor<4xf32>, tensor<1xi8>) -> tensor<4x3xf32>
    attributes {udon.onnx.operation = "DequantizeLinear", udon.onnx.provider = "udonatenDequantize"}
func.func private @__static_q() -> tensor<4x3xi8>
    attributes {udoncl.static_tensor = {byte_length = 12 : i64, id = 0 : i64}}
func.func private @__static_scale() -> tensor<4xf32>
    attributes {udoncl.static_tensor = {byte_length = 16 : i64, id = 1 : i64}}
func.func private @__static_zero() -> tensor<1xi8>
    attributes {udoncl.static_tensor = {byte_length = 1 : i64, id = 2 : i64}}
func.func @main_graph(%x: tensor<1xf32> {onnx.name = "x"}) -> (tensor<4x3xf32> {onnx.name = "y"}) {
  %q = func.call @__static_q() : () -> tensor<4x3xi8>
  %scale = func.call @__static_scale() : () -> tensor<4xf32>
  %zero = func.call @__static_zero() : () -> tensor<1xi8>
  // expected-error @below {{ONNX DequantizeLinear zero point must have the shape of its scale}}
  %y = func.call @__udon_onnx_dq(%q, %scale, %zero) {udon.onnx.attributes = {axis = 0 : si64}}
      : (tensor<4x3xi8>, tensor<4xf32>, tensor<1xi8>) -> tensor<4x3xf32>
  return %y : tensor<4x3xf32>
}
