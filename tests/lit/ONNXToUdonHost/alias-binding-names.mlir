// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-attach-onnx-host-metadata %s | %FileCheck %s

// A forwarded value still occupies independently named ports. The binding
// manifest and generated C runtime registry must both agree with the ONNX
// function's input and result names.
func.func @main_graph(%input: tensor<4xf32> {onnx.name = "x"})
    -> (tensor<4xf32> {onnx.name = "y"}, tensor<4xf32> {onnx.name = "z"}) {
  return %input, %input : tensor<4xf32>, tensor<4xf32>
}

// CHECK: udoncl.onnx_binding
// CHECK-SAME: inputs = [
// CHECK-SAME: name = "x"
// CHECK-SAME: outputs = [
// CHECK-SAME: name = "y"
// CHECK-SAME: name = "z"
// CHECK-DAG: initial_value = array<i8: 120, 0>{{.*}}sym_name = "__udon_onnx_input_name_0"
// CHECK-DAG: initial_value = array<i8: 121, 0>{{.*}}sym_name = "__udon_onnx_output_name_0"
// CHECK-DAG: initial_value = array<i8: 122, 0>{{.*}}sym_name = "__udon_onnx_output_name_1"
