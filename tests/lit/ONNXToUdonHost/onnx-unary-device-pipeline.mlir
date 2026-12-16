// RUN: %vrc-opt --udoncl-infer-onnx-shapes --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.10
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph=fuse-device-nodes=false --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.10 > %t.11
// RUN: %FileCheck %s --check-prefix=OWNERSHIP < %t.11
// RUN: %FileCheck %s --check-prefix=STAGE11X '--implicit-check-not=__udon_onnx_binding_event' '--implicit-check-not=call @udononnxCos' '--implicit-check-not=call @udononnxSin' '--implicit-check-not=call @udononnxNeg' < %t.11
// RUN: %FileCheck %s --check-prefix=STAGE11X1 < %t.11
// RUN: %FileCheck %s --check-prefix=STAGE11X2 < %t.11
// RUN: %FileCheck %s --check-prefix=STAGE11X3 < %t.11
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.10 > %t.12
// RUN: %FileCheck %s --check-prefix=DISPATCH < %t.12
// RUN: %FileCheck %s --check-prefix=STAGE12X '--implicit-check-not=__udon_onnx_device_buffer_' < %t.12
// RUN: %FileCheck %s --check-prefix=STAGE12X1 < %t.12
// RUN: %FileCheck %s --check-prefix=STAGE12X2 < %t.12
// RUN: %FileCheck %s --check-prefix=STAGE12X3 < %t.12
// RUN: %FileCheck %s --check-prefix=STAGE12X4 < %t.12
// RUN: %FileCheck %s --check-prefix=STAGE12X5 < %t.12

// OWNERSHIP: "udonhl.global"() {{.*}}initial_value = 0 : i32,{{.*}}storage_type = !udonhl.ptr<0>, sym_name = "__udon_onnx_device_buffer_1"
// OWNERSHIP: "udonhl.global"() {{.*}}initial_value = 0 : i32,{{.*}}storage_type = i32, sym_name = "__udon_onnx_device_buffer_owned_1"
// OWNERSHIP: "udonhl.global"() {{.*}}initial_value = 0 : i32,{{.*}}storage_type = !udonhl.ptr<0>, sym_name = "__udon_onnx_device_buffer_2"
// OWNERSHIP: "udonhl.global"() {{.*}}initial_value = 0 : i32,{{.*}}storage_type = i32, sym_name = "__udon_onnx_device_buffer_owned_2"
// OWNERSHIP-LABEL: func.func @udononnxGeneratedCreate(
// OWNERSHIP: %[[CREATE0:[^ ]+]] = udonhl.address_of @__udon_onnx_device_buffer_owned_1
// OWNERSHIP: "udonhl.store"({{.*}}, %[[CREATE0]])
// OWNERSHIP: %[[CREATE1:[^ ]+]] = udonhl.address_of @__udon_onnx_device_buffer_owned_2
// OWNERSHIP: "udonhl.store"({{.*}}, %[[CREATE1]])
// OWNERSHIP-LABEL: func.func @udononnxGeneratedDispose(
// OWNERSHIP: %[[FREE0:[^ ]+]] = udonhl.address_of @__udon_onnx_device_buffer_owned_1
// OWNERSHIP: %[[OWNED0:[^ ]+]] = "udonhl.load"(%[[FREE0]])
// OWNERSHIP: arith.cmpi ne, %[[OWNED0]],
// OWNERSHIP: %[[FREE1:[^ ]+]] = udonhl.address_of @__udon_onnx_device_buffer_owned_2
// OWNERSHIP: %[[OWNED1:[^ ]+]] = "udonhl.load"(%[[FREE1]])
// OWNERSHIP: arith.cmpi ne, %[[OWNED1]],
// STAGE11X-DAG: udoncl.onnx_device_graph = true
// STAGE11X-DAG: udoncl.onnx_device_unsupported = []
// STAGE11X-DAG: storage_type = !udonhl.ptr<0>
// STAGE11X-DAG: initial_value = 0 : i32
// STAGE11X-DAG: storage_type = i32
// STAGE11X1-COUNT-1: call @__vrc_opencl_dispatch_udondnn_large_op_tensor
// STAGE11X1-NOT: call @__vrc_opencl_dispatch_udondnn_large_op_tensor
// STAGE11X2-COUNT-2: call @__vrc_opencl_dispatch_udondnn_large_activation
// STAGE11X2-NOT: call @__vrc_opencl_dispatch_udondnn_large_activation
// STAGE11X3-COUNT-3: call @__vrc_opencl_dispatch_udononnx_unary_f32
// STAGE11X3-NOT: call @__vrc_opencl_dispatch_udononnx_unary_f32
// DISPATCH: call @__vrc_opencl_dispatch_udononnx_fused_0(
// DISPATCH-NOT: call @__vrc_opencl_dispatch_
// STAGE12X-DAG: udoncl.onnx_device_graph = true
// STAGE12X1-COUNT-1: math.cos
// STAGE12X1-NOT: math.cos
// STAGE12X2-COUNT-1: math.sin
// STAGE12X2-NOT: math.sin
// STAGE12X3-COUNT-2: arith.negf
// STAGE12X3-NOT: arith.negf
// STAGE12X4-COUNT-2: math.exp
// STAGE12X4-NOT: math.exp
// STAGE12X5-COUNT-1: memref.load
// STAGE12X5-NOT: memref.load
// STAGE12X-DAG: call @__vrc_opencl_dispatch_udononnx_fused_0(

module {
  func.func @main_graph(%input: tensor<1x4xf32>) -> tensor<1x4xf32> {
    %product = "onnx.Mul"(%input, %input) :
        (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xf32>
    %cosine = "onnx.Cos"(%product) :
        (tensor<1x4xf32>) -> tensor<1x4xf32>
    %sine = "onnx.Sin"(%cosine) :
        (tensor<1x4xf32>) -> tensor<1x4xf32>
    %negative = "onnx.Neg"(%sine) :
        (tensor<1x4xf32>) -> tensor<1x4xf32>
    %sigmoid = "onnx.Sigmoid"(%negative) :
        (tensor<1x4xf32>) -> tensor<1x4xf32>
    %tanh = "onnx.Tanh"(%sigmoid) :
        (tensor<1x4xf32>) -> tensor<1x4xf32>
    "onnx.Return"(%tanh) : (tensor<1x4xf32>) -> ()
  }
}
