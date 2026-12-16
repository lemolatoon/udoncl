// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.25
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.25 > %t.26
// RUN: %FileCheck %s --check-prefix=OWNERSHIP < %t.26
// RUN: %FileCheck %s --check-prefix=STAGE26X '--implicit-check-not=call @udonatenRmsNorm' < %t.26
// RUN: %FileCheck %s --check-prefix=STAGE26X1 < %t.26
// RUN: %FileCheck %s --check-prefix=STAGE26X2 < %t.26

// OWNERSHIP: "udonhl.global"() {{.*}}initial_value = 0 : i32,{{.*}}storage_type = !udonhl.ptr<0>, sym_name = "__udon_onnx_operator_scratch"
// OWNERSHIP: "udonhl.global"() {{.*}}initial_value = 0 : i32,{{.*}}storage_type = i32, sym_name = "__udon_onnx_operator_scratch_owned"
// OWNERSHIP-LABEL: func.func @udononnxGeneratedCreate(
// OWNERSHIP: %[[CREATE0:[^ ]+]] = udonhl.address_of @__udon_onnx_operator_scratch_owned
// OWNERSHIP: "udonhl.store"({{.*}}, %[[CREATE0]])
// OWNERSHIP-LABEL: func.func @udononnxGeneratedDispose(
// OWNERSHIP: %[[FREE0:[^ ]+]] = udonhl.address_of @__udon_onnx_operator_scratch_owned
// OWNERSHIP: %[[OWNED0:[^ ]+]] = "udonhl.load"(%[[FREE0]])
// OWNERSHIP: arith.cmpi ne, %[[OWNED0]],
// STAGE26X-DAG: udoncl.onnx_device_graph = true
// STAGE26X-DAG: udoncl.onnx_device_unsupported = []
// STAGE26X-DAG: @__udon_onnx_operator_scratch
// STAGE26X-DAG: storage_type = i32
// STAGE26X-DAG: arith.constant 65536 : i32
// STAGE26X1-COUNT-1: call @__vrc_opencl_dispatch_udonaten_arena_rms_norm_reduce
// STAGE26X1-NOT: call @__vrc_opencl_dispatch_udonaten_arena_rms_norm_reduce
// STAGE26X2-COUNT-1: call @__vrc_opencl_dispatch_udonaten_arena_rms_norm_finalize
// STAGE26X2-NOT: call @__vrc_opencl_dispatch_udonaten_arena_rms_norm_finalize

#weight = loc("Initializer_weight")
#epsilon = loc("Initializer_epsilon")
module {
  func.func @main_graph(%input: tensor<4x2048xf32> {onnx.name = "input"})
      -> tensor<4x2048xf32> {
    %weight = "onnx.Constant"() {
      value = dense<1.0> : tensor<2048xf32>
    } : () -> tensor<2048xf32> loc(#weight)
    %epsilon = "onnx.Constant"() {
      value = dense<1.0e-5> : tensor<f32>
    } : () -> tensor<f32> loc(#epsilon)
    %output = "onnx.Custom"(%input, %weight, %epsilon)
        <{function_name = "RmsNorm"}>
        {domain_name = "com.lemolatoon.udoncl"} :
        (tensor<4x2048xf32>, tensor<2048xf32>, tensor<f32>)
        -> tensor<4x2048xf32>
    "onnx.Return"(%output) : (tensor<4x2048xf32>) -> ()
  }
}
