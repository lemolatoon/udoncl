// RUN: %vrc-opt --verify-each=false --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s --verify-diagnostics

module {
  func.func @main_graph(%input: tensor<1x4xf32>) -> tensor<1x4xf32> {
    // expected-error@+1 {{unsupported ONNX operator Log}}
    %result = "onnx.Log"(%input) : (tensor<1x4xf32>) -> tensor<1x4xf32>
    return %result : tensor<1x4xf32>
  }
}
