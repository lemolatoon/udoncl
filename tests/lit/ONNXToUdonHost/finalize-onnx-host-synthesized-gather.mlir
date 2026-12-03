// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// An ONNX Gather beyond the library gather kernel (20000 result words) is
// a re-indexing node of the synthesized kernels: it reads the low word of
// the int64 index of its output row, counts a negative one from the end,
// clamps it into the table and reads that table row; it fuses with the Mul
// that reads it.

module {
  func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @__udon_onnx_gather(tensor<1000x100xf32>, tensor<2x100xi64>) -> tensor<2x100x100xf32>
      attributes {udon.onnx.operation = "Gather", udon.onnx.provider = "udononnxGather"}
  func.func private @__udon_onnx_mul(tensor<2x100x100xf32>, tensor<2x100x100xf32>) -> tensor<2x100x100xf32>
      attributes {udon.onnx.operation = "Mul", udon.onnx.provider = "udonatenMul"}
  func.func private @__static_table() -> tensor<1000x100xf32>
      attributes {udoncl.static_tensor = {byte_length = 400000 : i64, id = 0 : i64}}
  func.func @main_graph(%ids: tensor<2x100xi64> {onnx.name = "ids"}) -> (tensor<2x100x100xf32> {onnx.name = "y"}) {
    %table = func.call @__static_table() : () -> tensor<1000x100xf32>
    %rows = func.call @__udon_onnx_gather(%table, %ids) {udon.onnx.attributes = {axis = 0 : si64}}
        : (tensor<1000x100xf32>, tensor<2x100xi64>) -> tensor<2x100x100xf32>
    %y = func.call @__udon_onnx_mul(%rows, %rows) : (tensor<2x100x100xf32>, tensor<2x100x100xf32>) -> tensor<2x100x100xf32>
    return %y : tensor<2x100x100xf32>
  }
}

// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<100000xf32>, %{{.*}}: memref<400xf32>, %{{.*}}: memref<24576xf32>) kernel
// CHECK: arith.bitcast %{{.*}} : f32 to i32
// CHECK: arith.cmpi slt
// CHECK: arith.addi %{{.*}}, %c1000_i32
// CHECK: arith.minui %{{.*}}, %c999_i32
// CHECK: %[[X:.*]] = memref.load
// CHECK: arith.mulf %[[X]], %[[X]]
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven
