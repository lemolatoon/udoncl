// RUN: %vrc-opt --udoncl-raise-arith-constants-to-onnx %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-raise-arith-constants-to-onnx --shape-inference \
// RUN:   --constprop-onnx %s | %FileCheck %s --check-prefix=FOLD

// udoncl-infer-onnx-shapes folds statically known values into
// arith.constant, which ONNX-MLIR's constant propagation and shape
// inference do not read as constants: a Sqrt or Div of such a value stays,
// and an Expand by such a shape stays dynamic. Every tensor arith.constant
// becomes an onnx.Constant of the same value; scalars and non-tensor
// constants stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-DAG: onnx.Constant dense<6.400000e+01> : tensor<1xf32>
// CHECK-DAG: onnx.Constant dense<[2, 1]> : tensor<2xi64>
// CHECK-DAG: arith.constant 3 : i32
// CHECK-NOT: arith.constant dense
// FOLD-LABEL: func.func @main_graph
// FOLD-DAG: onnx.Constant dense<1.250000e-01> : tensor<1xf32>
// FOLD-DAG: "onnx.Expand"(%arg0, %{{.*}}) : (tensor<1xf32>, tensor<2xi64>) -> tensor<2x1xf32>
// FOLD-NOT: onnx.Sqrt
// FOLD-NOT: onnx.Div
func.func @main_graph(%t: tensor<1xf32>) -> (tensor<*xf32>, tensor<*xf32>, i32) {
  %e = arith.constant dense<64.0> : tensor<1xf32>
  %one = onnx.Constant dense<1.0> : tensor<1xf32>
  %root = "onnx.Sqrt"(%e) : (tensor<1xf32>) -> tensor<*xf32>
  %scale = "onnx.Div"(%one, %root) : (tensor<1xf32>, tensor<*xf32>) -> tensor<*xf32>
  %shape = arith.constant dense<[2, 1]> : tensor<2xi64>
  %expanded = "onnx.Expand"(%t, %shape) : (tensor<1xf32>, tensor<2xi64>) -> tensor<*xf32>
  %scalar = arith.constant 3 : i32
  onnx.Return %scale, %expanded, %scalar : tensor<*xf32>, tensor<*xf32>, i32
}
