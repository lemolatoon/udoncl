// RUN: %vrc-opt --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.49
// RUN: not %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.49 2>&1 | %FileCheck %s --check-prefix=ERROR

// ERROR: error: ONNX Host fallback cannot call Device-pointer provider udonblasSgemm for MatMul

module {
  func.func @main_graph(
      %matrix: tensor<1x4xf32>, %weight: tensor<4x4xf32>,
      %left: tensor<2x2xi64>, %right: tensor<1xi64>)
      -> (tensor<1x4xf32>, tensor<2x2xi64>) {
    %product = "onnx.MatMul"(%matrix, %weight) :
        (tensor<1x4xf32>, tensor<4x4xf32>) -> tensor<1x4xf32>
    %sum = "onnx.Add"(%left, %right) :
        (tensor<2x2xi64>, tensor<1xi64>) -> tensor<2x2xi64>
    "onnx.Return"(%product, %sum) :
        (tensor<1x4xf32>, tensor<2x2xi64>) -> ()
  }
}
