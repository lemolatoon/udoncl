// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.3
// RUN: %FileCheck %s --check-prefix=STAGE3X '--implicit-check-not=onnx.Constant' < %t.3
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.3 > %t.4
// RUN: %FileCheck %s --check-prefix=STAGE4X '--implicit-check-not=__udon_onnx_static_1' '--implicit-check-not=call @udonclAdoptStaticBuffer' '--implicit-check-not=@__udon_onnx_device_buffer_1' '--implicit-check-not=__udon_onnx_device_buffer_owned_' '--implicit-check-not=__udon_onnx_operator_scratch_owned' '--implicit-check-not=call @clReleaseMemObject' < %t.4

// STAGE3X-DAG: udoncl.static_tensors
// STAGE3X-DAG: name = "weight"
// STAGE3X-DAG: data_type = "float32"
// STAGE3X-DAG: byte_length = 16 : i64
// STAGE3X-DAG: layout = "row_major_contiguous"
// STAGE3X-DAG: alignment = 4 : i64
// STAGE3X-DAG: byte_strides = array<i64: 8, 4>
// STAGE3X-DAG: ad73b9acd6e4a74b2f5bb5386658ce3bb146cd040a1867646ab3b973fb6632b1
// STAGE3X-DAG: call @__udoncl_static_tensor_0
// STAGE4X-DAG: udoncl.static_tensors
// STAGE4X-DAG: call @__vrc_opencl_static_tensor
// STAGE4X-DAG: call @__vrc_opencl_buffer_copy
// STAGE4X-DAG: func.func @udononnxGeneratedDispose

#initializer = loc("Initializer_weight")
module {
  func.func @main_graph(%input: tensor<1xf32> {onnx.name = "input"}) -> tensor<2x2xf32> {
    %weight = "onnx.Constant"() {value = dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>} : () -> tensor<2x2xf32> loc(#initializer)
    "onnx.Return"(%weight) : (tensor<2x2xf32>) -> ()
  }
}
