// RUN: %vrc-opt --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.47
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.47 > %t.48
// RUN: %FileCheck %s --check-prefix=STAGE48X < %t.48

// STAGE48X-DAG: call @udononnxAdd

module {
  func.func @main_graph(%left: tensor<2x2xi64>, %right: tensor<1xi64>)
      -> tensor<2x2xi64> {
    %result = "onnx.Add"(%left, %right) :
        (tensor<2x2xi64>, tensor<1xi64>) -> tensor<2x2xi64>
    "onnx.Return"(%result) : (tensor<2x2xi64>) -> ()
  }
}
