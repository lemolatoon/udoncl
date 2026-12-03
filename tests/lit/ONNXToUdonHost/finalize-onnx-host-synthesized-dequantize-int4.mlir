// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// The frontend writes an int4 DequantizeLinear with blocks (opset 21) as
// com.lemolatoon.udoncl UdonclDequantizeLinear of its packed bytes: 5 x 4
// int4 values in 10 bytes, blocks of 2 along axis 0 (3 x 4 scales). The
// kernel reads nibble e % 2 of byte e / 2 (word e / 8), sign-extends it and
// multiplies it by the scale of [row / 2, column].

module {
  func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @__udon_onnx_dq(tensor<10xi8>, tensor<3x4xf32>) -> tensor<5x4xf32>
      attributes {udon.onnx.operation = "DequantizeLinear", udon.onnx.provider = "udonatenDequantize"}
  func.func private @__udon_onnx_add(tensor<5x4xf32>, tensor<5x4xf32>) -> tensor<5x4xf32>
      attributes {udon.onnx.operation = "Add", udon.onnx.provider = "udonatenAdd"}
  func.func private @__static_q() -> tensor<10xi8>
      attributes {udoncl.static_tensor = {byte_length = 10 : i64, id = 0 : i64}}
  func.func private @__static_scale() -> tensor<3x4xf32>
      attributes {udoncl.static_tensor = {byte_length = 48 : i64, id = 1 : i64}}
  func.func @main_graph(%x: tensor<5x4xf32> {onnx.name = "x"}) -> (tensor<5x4xf32> {onnx.name = "y"}) {
    %q = func.call @__static_q() : () -> tensor<10xi8>
    %scale = func.call @__static_scale() : () -> tensor<3x4xf32>
    %w = func.call @__udon_onnx_dq(%q, %scale) {udon.onnx.attributes = {axis = 0 : si64, block_size = 2 : si64, element_type = 22 : si64, shape = [5, 4]}}
        : (tensor<10xi8>, tensor<3x4xf32>) -> tensor<5x4xf32>
    %y = func.call @__udon_onnx_add(%w, %x) : (tensor<5x4xf32>, tensor<5x4xf32>) -> tensor<5x4xf32>
    return %y : tensor<5x4xf32>
  }
}

// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<3xf32>, %{{.*}}: memref<12xf32>, %{{.*}}: memref<20xf32>, %{{.*}}: memref<8192xf32>) kernel
// CHECK: arith.bitcast %{{.*}} : f32 to i32
// CHECK: arith.shrui
// CHECK: arith.andi %{{.*}}, %c15_i32
// CHECK: arith.xori %{{.*}}, %c8_i32
// CHECK: arith.subi %{{.*}}, %c8_i32
// CHECK: arith.sitofp
// CHECK: arith.mulf
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven
