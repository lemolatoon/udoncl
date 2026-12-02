// RUN: %vrc-opt --udoncl-lower-onnx-to-host %s | %FileCheck %s

// ONNX Resize is an UdonATen nearest upsampling (ATen upsample_nearest).

// CHECK: func.func private @__udon_onnx_resize_0(tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
// CHECK-SAME: udon.onnx.operation = "Resize"
// CHECK-SAME: udon.onnx.provider = "udonatenUpsampleNearest"
func.func @main_graph(%x: tensor<1x2x4x4xf32>) -> tensor<1x2x8x8xf32> {
  %scales = onnx.Constant dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>
  %none = "onnx.NoValue"() {value} : () -> none
  %y = "onnx.Resize"(%x, %none, %scales, %none)
      <{antialias = 0 : si64, coordinate_transformation_mode = "asymmetric",
        cubic_coeff_a = -7.500000e-01 : f32, exclude_outside = 0 : si64,
        extrapolation_value = 0.000000e+00 : f32,
        keep_aspect_ratio_policy = "stretch", mode = "nearest",
        nearest_mode = "floor"}>
      : (tensor<1x2x4x4xf32>, none, tensor<4xf32>, none) -> tensor<1x2x8x8xf32>
  "onnx.Return"(%y) : (tensor<1x2x8x8xf32>) -> ()
}
