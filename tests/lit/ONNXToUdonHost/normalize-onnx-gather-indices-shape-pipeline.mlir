// RUN: %vrc-opt --shape-inference --udoncl-normalize-onnx-gather-indices \
// RUN:   --simplify-shape-related-ops-onnx --constprop-onnx --canonicalize %s \
// RUN:   | %FileCheck %s

// ONNX-MLIR's shape simplification passes Gather(Shape(x), indices) through
// to the gathered dims, but normalizes a negative index with the rank of
// the 1-D shape tensor (one) instead of its length, so Gather(Shape(x), -1)
// became the first dim of x. With the indices normalized first it is the
// last one, as ONNX defines (a torch chunk exports exactly this).

// CHECK-LABEL: func.func @main_graph
// CHECK-DAG: %[[LAST:.*]] = onnx.Constant dense<5> : tensor<1xi64>
// CHECK-DAG: %[[DYNAMIC:.*]] = "onnx.Dim"(%arg1) <{axis = 2 : si64}>
// CHECK: onnx.Return %[[LAST]], %[[DYNAMIC]]
func.func @main_graph(%x: tensor<2x3x5xf32>, %y: tensor<?x3x?xf32>)
    -> (tensor<*xi64>, tensor<*xi64>) {
  %index = onnx.Constant dense<-1> : tensor<1xi64>
  %shape = "onnx.Shape"(%x) <{start = 0 : si64}>
      : (tensor<2x3x5xf32>) -> tensor<*xi64>
  %last = "onnx.Gather"(%shape, %index) <{axis = 0 : si64}>
      : (tensor<*xi64>, tensor<1xi64>) -> tensor<*xi64>
  %dynamic_shape = "onnx.Shape"(%y) <{start = 0 : si64}>
      : (tensor<?x3x?xf32>) -> tensor<*xi64>
  %dynamic = "onnx.Gather"(%dynamic_shape, %index) <{axis = 0 : si64}>
      : (tensor<*xi64>, tensor<1xi64>) -> tensor<*xi64>
  onnx.Return %last, %dynamic : tensor<*xi64>, tensor<*xi64>
}
