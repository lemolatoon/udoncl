// RUN: %vrc-opt --udoncl-decompose-onnx-split %s | %FileCheck %s

// Split along an axis with a static extent is one unit-step Slice per
// result, over consecutive ranges of the axis: the constant sizes, or equal
// parts without them. Another axis may be dynamic.

module {
  func.func @split(%input: tensor<1x12x1xf32>, %rows: tensor<1x?x6xf32>)
      -> (tensor<1x4x1xf32>, tensor<1x2x1xf32>, tensor<1x6x1xf32>,
          tensor<1x?x3xf32>, tensor<1x?x3xf32>) {
    %sizes = onnx.Constant dense<[4, 2, 6]> : tensor<3xi64>
    %none = "onnx.NoValue"() {value} : () -> none
    %parts:3 = "onnx.Split"(%input, %sizes) <{axis = 1 : si64}>
        : (tensor<1x12x1xf32>, tensor<3xi64>)
        -> (tensor<1x4x1xf32>, tensor<1x2x1xf32>, tensor<1x6x1xf32>)
    %halves:2 = "onnx.Split"(%rows, %none) <{axis = -1 : si64}>
        : (tensor<1x?x6xf32>, none) -> (tensor<1x?x3xf32>, tensor<1x?x3xf32>)
    "onnx.Return"(%parts#0, %parts#1, %parts#2, %halves#0, %halves#1)
        : (tensor<1x4x1xf32>, tensor<1x2x1xf32>, tensor<1x6x1xf32>,
           tensor<1x?x3xf32>, tensor<1x?x3xf32>) -> ()
  }
}

// CHECK-LABEL: func.func @split
// CHECK-SAME: (%[[X:.*]]: tensor<1x12x1xf32>, %[[R:.*]]: tensor<1x?x6xf32>)
// CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<1xi64>
// CHECK-DAG: %[[FOUR:.*]] = arith.constant dense<4> : tensor<1xi64>
// CHECK-DAG: %[[SIX:.*]] = arith.constant dense<6> : tensor<1xi64>
// CHECK-DAG: %[[TWELVE:.*]] = arith.constant dense<12> : tensor<1xi64>
// CHECK-DAG: %[[ONE:.*]] = arith.constant dense<1> : tensor<1xi64>
// CHECK-DAG: %[[TWO:.*]] = arith.constant dense<2> : tensor<1xi64>
// CHECK-DAG: %[[THREE:.*]] = arith.constant dense<3> : tensor<1xi64>
// CHECK-DAG: %[[A:.*]] = "onnx.Slice"(%[[X]], %[[ZERO]], %[[FOUR]], %[[ONE]], %[[ONE]]) : {{.*}} -> tensor<1x4x1xf32>
// CHECK-DAG: %[[B:.*]] = "onnx.Slice"(%[[X]], %[[FOUR]], %[[SIX]], %[[ONE]], %[[ONE]]) : {{.*}} -> tensor<1x2x1xf32>
// CHECK-DAG: %[[C:.*]] = "onnx.Slice"(%[[X]], %[[SIX]], %[[TWELVE]], %[[ONE]], %[[ONE]]) : {{.*}} -> tensor<1x6x1xf32>
// CHECK-DAG: %[[D:.*]] = "onnx.Slice"(%[[R]], %[[ZERO]], %[[THREE]], %[[TWO]], %[[ONE]]) : {{.*}} -> tensor<1x?x3xf32>
// CHECK-DAG: %[[E:.*]] = "onnx.Slice"(%[[R]], %[[THREE]], %[[SIX]], %[[TWO]], %[[ONE]]) : {{.*}} -> tensor<1x?x3xf32>
// CHECK-NOT: onnx.Split
// CHECK: onnx.Return %[[A]], %[[B]], %[[C]], %[[D]], %[[E]]
