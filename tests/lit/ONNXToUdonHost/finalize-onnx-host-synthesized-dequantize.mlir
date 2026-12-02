// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// ONNX DequantizeLinear of a constant int8 tensor is a per-element node of
// the synthesized kernels: it reads byte e % 4 of word e / 4 of the packed
// values (3 words for 10 bytes) and of the zero point, sign-extends them,
// and multiplies their difference by the scale of the element's index of
// the axis; it fuses with the Add that reads it.

module {
  func.func private @clEnqueueMarkerWithWaitList(!udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @__udon_onnx_dq(tensor<2x5xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<2x5xf32>
      attributes {udon.onnx.operation = "DequantizeLinear", udon.onnx.provider = "udonatenDequantize"}
  func.func private @__udon_onnx_add(tensor<2x5xf32>, tensor<2x5xf32>) -> tensor<2x5xf32>
      attributes {udon.onnx.operation = "Add", udon.onnx.provider = "udonatenAdd"}
  func.func private @__static_q() -> tensor<2x5xi8>
      attributes {udoncl.static_tensor = {byte_length = 10 : i64, id = 0 : i64}}
  func.func private @__static_scale() -> tensor<2xf32>
      attributes {udoncl.static_tensor = {byte_length = 8 : i64, id = 1 : i64}}
  func.func private @__static_zero() -> tensor<2xi8>
      attributes {udoncl.static_tensor = {byte_length = 2 : i64, id = 2 : i64}}
  func.func @main_graph(%x: tensor<2x5xf32> {onnx.name = "x"}) -> (tensor<2x5xf32> {onnx.name = "y"}) {
    %q = func.call @__static_q() : () -> tensor<2x5xi8>
    %scale = func.call @__static_scale() : () -> tensor<2xf32>
    %zero = func.call @__static_zero() : () -> tensor<2xi8>
    %w = func.call @__udon_onnx_dq(%q, %scale, %zero) {udon.onnx.attributes = {axis = 0 : si64}}
        : (tensor<2x5xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<2x5xf32>
    %y = func.call @__udon_onnx_add(%w, %x) : (tensor<2x5xf32>, tensor<2x5xf32>) -> tensor<2x5xf32>
    return %y : tensor<2x5xf32>
  }
}

// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(
// CHECK: gpu.func @udononnx_fused_0(%{{.*}}: memref<3xf32>, %{{.*}}: memref<2xf32>, %{{.*}}: memref<1xf32>, %{{.*}}: memref<10xf32>, %{{.*}}: memref<8192xf32>) kernel
// CHECK: arith.bitcast %{{.*}} : f32 to i32
// CHECK: arith.shrui
// CHECK: arith.andi
// CHECK: arith.xori
// CHECK: arith.subi
// CHECK: arith.sitofp
// CHECK: arith.subf
// CHECK: arith.mulf
// CHECK: arith.addf
// PROVEN: gpu.func @udononnx_fused_0
// PROVEN-SAME: vrc.gather_proven
