// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals=model-name=unet --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata %s | %FileCheck %s --check-prefix=DEFAULT
// RUN: not %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals=model-name= %s 2>&1 | %FileCheck %s --check-prefix=EMPTY

// The name udononnxCreateSession names a model by is the registry's model
// name and the binding's model_name; it is "model" unless the build names
// it.

func.func private @__udon_onnx_add(
    tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi32>
    attributes {
      udon.onnx.operation = "Add",
      udon.onnx.provider = "udonatenAdd"
    }

func.func @main_graph(
    %left: tensor<1x4xi32> {onnx.name = "left"},
    %right: tensor<1x4xi32> {onnx.name = "right"})
    -> (tensor<1x4xi32> {onnx.name = "sum"}) {
  %sum = func.call @__udon_onnx_add(%left, %right)
      : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi32>
  return %sum : tensor<1x4xi32>
}

// CHECK: module attributes {
// CHECK-SAME: model_name = "unet"
// CHECK-SAME: udoncl.onnx_model_name = "unet"
// CHECK: initial_value = array<i8: 117, 110, 101, 116, 0>
// CHECK-SAME: sym_name = "__udon_onnx_model_name"

// DEFAULT: module attributes {
// DEFAULT-SAME: model_name = "model"
// DEFAULT-SAME: udoncl.onnx_model_name = "model"
// DEFAULT: initial_value = array<i8: 109, 111, 100, 101, 108, 0>
// DEFAULT-SAME: sym_name = "__udon_onnx_model_name"

// EMPTY: error: ONNX model name must be non-empty without NUL
