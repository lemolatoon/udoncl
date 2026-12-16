// RUN: %vrc-opt --udoncl-infer-onnx-shapes --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.20
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.20 > %t.21
// RUN: %FileCheck %s --check-prefix=OWNERSHIP < %t.21
// RUN: %FileCheck %s --check-prefix=SCRATCH < %t.21
// RUN: %FileCheck %s --check-prefix=STAGE21X < %t.21

// OWNERSHIP: "udonhl.global"() {{.*}}initial_value = 0 : i32,{{.*}}storage_type = !udonhl.ptr<0>, sym_name = "__udon_onnx_operator_scratch"
// OWNERSHIP: "udonhl.global"() {{.*}}initial_value = 0 : i32,{{.*}}storage_type = i32, sym_name = "__udon_onnx_operator_scratch_owned"
// OWNERSHIP-LABEL: func.func @udononnxGeneratedCreate(
// OWNERSHIP: %[[CREATE0:[^ ]+]] = udonhl.address_of @__udon_onnx_operator_scratch_owned
// OWNERSHIP: "udonhl.store"({{.*}}, %[[CREATE0]])
// OWNERSHIP-LABEL: func.func @udononnxGeneratedDispose(
// OWNERSHIP: %[[FREE0:[^ ]+]] = udonhl.address_of @__udon_onnx_operator_scratch_owned
// OWNERSHIP: %[[OWNED0:[^ ]+]] = "udonhl.load"(%[[FREE0]])
// OWNERSHIP: arith.cmpi ne, %[[OWNED0]],
// SCRATCH: call @__vrc_opencl_dispatch_udonblas_arena_sgemm({{[^,]+}}, {{[^,]+}}, [[SCRATCH:%[^,]+]],
// SCRATCH: call @__vrc_opencl_dispatch_udondnn_large_op_tensor([[SCRATCH]],
// STAGE21X-DAG: @__udon_onnx_operator_scratch
// STAGE21X-DAG: storage_type = i32

module {
  func.func @main_graph(%input: tensor<1x144xf32>,
                        %weight: tensor<144x10xf32>,
                        %bias: tensor<10xf32>) -> tensor<1x10xf32> {
    %output = "onnx.Gemm"(%input, %weight, %bias)
        {alpha = 1.0 : f32, beta = 1.0 : f32,
         transA = 0 : si64, transB = 0 : si64} :
        (tensor<1x144xf32>, tensor<144x10xf32>, tensor<10xf32>) ->
        tensor<1x10xf32>
    "onnx.Return"(%output) : (tensor<1x10xf32>) -> ()
  }
}
