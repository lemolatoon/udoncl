// RUN: %vrc-opt --udoncl-normalize-onnx-gather-indices %s | %FileCheck %s

// A negative Gather index counts back from the end of the gathered axis:
// index + extent. With a constant index and a static extent the index
// becomes that non-negative index, so a later rewrite cannot normalize it
// with anything else. An index outside [-extent, extent) or an axis of
// unknown extent is left as it is.

module {
  // CHECK-LABEL: func.func @shape_dims
  // CHECK: %[[LAST:.*]] = onnx.Constant dense<2> : tensor<1xi64>
  // CHECK: "onnx.Gather"(%{{.*}}, %[[LAST]])
  // CHECK: %[[PAIR:.*]] = onnx.Constant dense<[1, 0]> : tensor<2xi64>
  // CHECK: "onnx.Gather"(%{{.*}}, %[[PAIR]])
  func.func @shape_dims(%x: tensor<?x3x?xf32>)
      -> (tensor<1xi64>, tensor<2xi64>) {
    %shape = "onnx.Shape"(%x) <{start = 0 : si64}>
        : (tensor<?x3x?xf32>) -> tensor<3xi64>
    %last_index = onnx.Constant dense<-1> : tensor<1xi64>
    %pair_index = onnx.Constant dense<[-2, 0]> : tensor<2xi64>
    %last = "onnx.Gather"(%shape, %last_index) <{axis = 0 : si64}>
        : (tensor<3xi64>, tensor<1xi64>) -> tensor<1xi64>
    %pair = "onnx.Gather"(%shape, %pair_index) <{axis = 0 : si64}>
        : (tensor<3xi64>, tensor<2xi64>) -> tensor<2xi64>
    onnx.Return %last, %pair : tensor<1xi64>, tensor<2xi64>
  }

  // A scalar index into a negative axis of a matrix.
  // CHECK-LABEL: func.func @matrix_axis
  // CHECK: %[[INDEX:.*]] = onnx.Constant dense<5> : tensor<i32>
  // CHECK: "onnx.Gather"(%arg0, %[[INDEX]]) <{axis = -1 : si64}>
  func.func @matrix_axis(%data: tensor<4x7xf32>) -> tensor<4xf32> {
    %index = onnx.Constant dense<-2> : tensor<i32>
    %column = "onnx.Gather"(%data, %index) <{axis = -1 : si64}>
        : (tensor<4x7xf32>, tensor<i32>) -> tensor<4xf32>
    onnx.Return %column : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @left_alone
  // CHECK: %[[OUTSIDE:.*]] = onnx.Constant dense<-4> : tensor<1xi64>
  // CHECK: %[[NEGATIVE:.*]] = onnx.Constant dense<-1> : tensor<1xi64>
  // CHECK: "onnx.Gather"(%{{.*}}, %[[OUTSIDE]])
  // CHECK: "onnx.Gather"(%arg1, %[[NEGATIVE]])
  // CHECK: "onnx.Gather"(%{{.*}}, %arg2)
  func.func @left_alone(%x: tensor<?x3x?xf32>, %dynamic: tensor<?x2xf32>,
                        %runtime: tensor<1xi64>)
      -> (tensor<1xi64>, tensor<1x2xf32>, tensor<1xi64>) {
    %shape = "onnx.Shape"(%x) <{start = 0 : si64}>
        : (tensor<?x3x?xf32>) -> tensor<3xi64>
    %outside = onnx.Constant dense<-4> : tensor<1xi64>
    %negative = onnx.Constant dense<-1> : tensor<1xi64>
    %a = "onnx.Gather"(%shape, %outside) <{axis = 0 : si64}>
        : (tensor<3xi64>, tensor<1xi64>) -> tensor<1xi64>
    %b = "onnx.Gather"(%dynamic, %negative) <{axis = 0 : si64}>
        : (tensor<?x2xf32>, tensor<1xi64>) -> tensor<1x2xf32>
    %c = "onnx.Gather"(%shape, %runtime) <{axis = 0 : si64}>
        : (tensor<3xi64>, tensor<1xi64>) -> tensor<1xi64>
    onnx.Return %a, %b, %c : tensor<1xi64>, tensor<1x2xf32>, tensor<1xi64>
  }
}
