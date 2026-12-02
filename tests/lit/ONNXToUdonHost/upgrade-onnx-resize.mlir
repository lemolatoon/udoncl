// RUN: %vrc-opt --udoncl-upgrade-onnx-resize %s | %FileCheck %s

// ONNX-MLIR infers no shape for the Resize of opsets 13 and 18
// (onnx.ResizeV13, onnx.ResizeV18). Each becomes the opset 19 Resize with
// the same operands and attributes; Resize 13 gets the opset 19 defaults of
// the attributes it lacks (antialias 0, no axes, keep_aspect_ratio_policy
// stretch), which is what it computes. The Resize of opsets 10 and 11 is
// left alone: opset 11 has a coordinate transformation mode opset 19
// removed (tf_half_pixel_for_nn) and opset 10 has another signature.

module {
  // CHECK-LABEL: func.func @scales
  // CHECK: %[[Y:.*]] = "onnx.Resize"(%arg0, %{{.*}}, %{{.*}}, %{{.*}}) <{antialias = 0 : si64, coordinate_transformation_mode = "asymmetric", cubic_coeff_a = -7.500000e-01 : f32, exclude_outside = 0 : si64, extrapolation_value = 0.000000e+00 : f32, keep_aspect_ratio_policy = "stretch", mode = "nearest", nearest_mode = "floor"}> {onnx_node_name = "up"} : (tensor<1x8x4x4xf32>, none, tensor<4xf32>, none) -> tensor<*xf32>
  // CHECK-NOT: ResizeV13
  // CHECK: onnx.Return %[[Y]]
  func.func @scales(%x: tensor<1x8x4x4xf32>) -> tensor<*xf32> {
    %scales = onnx.Constant dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>
    %none = "onnx.NoValue"() {value} : () -> none
    %y = "onnx.ResizeV13"(%x, %none, %scales, %none)
        <{coordinate_transformation_mode = "asymmetric",
          cubic_coeff_a = -7.500000e-01 : f32, exclude_outside = 0 : si64,
          extrapolation_value = 0.000000e+00 : f32, mode = "nearest",
          nearest_mode = "floor"}> {onnx_node_name = "up"}
        : (tensor<1x8x4x4xf32>, none, tensor<4xf32>, none) -> tensor<*xf32>
    onnx.Return %y : tensor<*xf32>
  }

  // Sizes and a region of interest are kept as they are.
  // CHECK-LABEL: func.func @sizes_and_roi
  // CHECK: "onnx.Resize"(%arg0, %arg1, %{{.*}}, %arg2) <{antialias = 0 : si64, coordinate_transformation_mode = "tf_crop_and_resize", cubic_coeff_a = -5.000000e-01 : f32, exclude_outside = 1 : si64, extrapolation_value = 2.500000e-01 : f32, keep_aspect_ratio_policy = "stretch", mode = "linear", nearest_mode = "round_prefer_floor"}> : (tensor<1x2x4x4xf32>, tensor<8xf32>, none, tensor<4xi64>) -> tensor<*xf32>
  func.func @sizes_and_roi(%x: tensor<1x2x4x4xf32>, %roi: tensor<8xf32>,
                           %sizes: tensor<4xi64>) -> tensor<*xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %y = "onnx.ResizeV13"(%x, %roi, %none, %sizes)
        <{coordinate_transformation_mode = "tf_crop_and_resize",
          cubic_coeff_a = -5.000000e-01 : f32, exclude_outside = 1 : si64,
          extrapolation_value = 2.500000e-01 : f32, mode = "linear",
          nearest_mode = "round_prefer_floor"}>
        : (tensor<1x2x4x4xf32>, tensor<8xf32>, none, tensor<4xi64>)
        -> tensor<*xf32>
    onnx.Return %y : tensor<*xf32>
  }

  // Resize 18 already has every attribute of Resize 19.
  // CHECK-LABEL: func.func @opset18
  // CHECK: "onnx.Resize"(%arg0, %{{.*}}, %{{.*}}, %{{.*}}) <{antialias = 1 : si64, axes = [2, 3], coordinate_transformation_mode = "half_pixel", cubic_coeff_a = -7.500000e-01 : f32, exclude_outside = 0 : si64, extrapolation_value = 0.000000e+00 : f32, keep_aspect_ratio_policy = "not_larger", mode = "cubic", nearest_mode = "round_prefer_floor"}> : (tensor<1x2x4x4xf32>, none, tensor<2xf32>, none) -> tensor<*xf32>
  func.func @opset18(%x: tensor<1x2x4x4xf32>) -> tensor<*xf32> {
    %scales = onnx.Constant dense<[2.0, 2.0]> : tensor<2xf32>
    %none = "onnx.NoValue"() {value} : () -> none
    %y = "onnx.ResizeV18"(%x, %none, %scales, %none)
        <{antialias = 1 : si64, axes = [2, 3],
          coordinate_transformation_mode = "half_pixel",
          cubic_coeff_a = -7.500000e-01 : f32, exclude_outside = 0 : si64,
          extrapolation_value = 0.000000e+00 : f32,
          keep_aspect_ratio_policy = "not_larger", mode = "cubic",
          nearest_mode = "round_prefer_floor"}>
        : (tensor<1x2x4x4xf32>, none, tensor<2xf32>, none) -> tensor<*xf32>
    onnx.Return %y : tensor<*xf32>
  }

  // CHECK-LABEL: func.func @opset11
  // CHECK: "onnx.ResizeV11"
  func.func @opset11(%x: tensor<1x2x4x4xf32>, %roi: tensor<8xf32>)
      -> tensor<*xf32> {
    %scales = onnx.Constant dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>
    %none = "onnx.NoValue"() {value} : () -> none
    %y = "onnx.ResizeV11"(%x, %roi, %scales, %none)
        <{coordinate_transformation_mode = "tf_half_pixel_for_nn",
          cubic_coeff_a = -7.500000e-01 : f32, exclude_outside = 0 : si64,
          extrapolation_value = 0.000000e+00 : f32, mode = "nearest",
          nearest_mode = "round_prefer_floor"}>
        : (tensor<1x2x4x4xf32>, tensor<8xf32>, tensor<4xf32>, none)
        -> tensor<*xf32>
    onnx.Return %y : tensor<*xf32>
  }
}
