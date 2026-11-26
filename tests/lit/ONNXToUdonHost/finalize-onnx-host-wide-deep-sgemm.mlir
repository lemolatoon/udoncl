// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s

// The attention of a 32768-token context with 32 query heads in 8 groups:
// the scores [8 x 4 x 32768] exceed the 131072-word surface of the large
// strided-batched kernel and run its wide variant (8192 x 128 words); the
// weighted sum of 32768 values has K beyond 8192 and runs its deep variant.

func.func private @clEnqueueMarkerWithWaitList(
    !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32

func.func private @__udon_onnx_matmul_scores(
    tensor<1x8x4x64xf32>, tensor<1x8x64x32768xf32>) -> tensor<1x8x4x32768xf32>
    attributes {
      udon.onnx.operation = "MatMul",
      udon.onnx.provider = "udonblasSgemm"
    }
func.func private @__udon_onnx_matmul_values(
    tensor<1x8x4x32768xf32>, tensor<1x8x32768x64xf32>) -> tensor<1x8x4x64xf32>
    attributes {
      udon.onnx.operation = "MatMul",
      udon.onnx.provider = "udonblasSgemm"
    }

func.func @main_graph(
    %queries: tensor<1x8x4x64xf32> {onnx.name = "queries"},
    %keys: tensor<1x8x64x32768xf32> {onnx.name = "keys"},
    %weights: tensor<1x8x4x32768xf32> {onnx.name = "weights"},
    %values: tensor<1x8x32768x64xf32> {onnx.name = "values"})
    -> (tensor<1x8x4x32768xf32> {onnx.name = "scores"},
        tensor<1x8x4x64xf32> {onnx.name = "attended"}) {
  %scores = func.call @__udon_onnx_matmul_scores(%queries, %keys)
      : (tensor<1x8x4x64xf32>, tensor<1x8x64x32768xf32>)
      -> tensor<1x8x4x32768xf32>
  %attended = func.call @__udon_onnx_matmul_values(%weights, %values)
      : (tensor<1x8x4x32768xf32>, tensor<1x8x32768x64xf32>)
      -> tensor<1x8x4x64xf32>
  return %scores, %attended
      : tensor<1x8x4x32768xf32>, tensor<1x8x4x64xf32>
}

// m, n, k, the strides of the three operands and the batch count.
// CHECK-LABEL: func.func @udononnxGeneratedRun(
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : i32
// CHECK-DAG: %[[C8:.*]] = arith.constant 8 : i32
// CHECK-DAG: %[[C64:.*]] = arith.constant 64 : i32
// CHECK-DAG: %[[C256:.*]] = arith.constant 256 : i32
// CHECK-DAG: %[[C32768:.*]] = arith.constant 32768 : i32
// CHECK-DAG: %[[C131072:.*]] = arith.constant 131072 : i32
// CHECK-DAG: %[[C2097152:.*]] = arith.constant 2097152 : i32
// CHECK: call @__vrc_opencl_dispatch_udonblas_arena_sgemm_strided_batched_wide(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[C4]], %[[C32768]], %[[C64]], %[[C256]], %[[C2097152]], %[[C131072]], %[[C8]],
// CHECK: call @__vrc_opencl_dispatch_udonblas_arena_sgemm_strided_batched_deep(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[C4]], %[[C64]], %[[C32768]], %[[C131072]], %[[C2097152]], %[[C256]], %[[C8]],
