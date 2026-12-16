// RUN: %vrc-opt --udoncl-materialize-onnx-constants --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.22
// RUN: %FileCheck %s --check-prefix=STAGE22X '--implicit-check-not=onnx.Constant' < %t.22
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.22 > %t.23
// RUN: %FileCheck %s --check-prefix=OWNERSHIP < %t.23
// RUN: %FileCheck %s --check-prefix=ACCUMULATION < %t.23
// RUN: %FileCheck %s --check-prefix=STAGE23X '--implicit-check-not=call @udononnxMatMulNBits' '--implicit-check-not=call @clEnqueueCopyBuffer' < %t.23
// RUN: %FileCheck %s --check-prefix=STAGE23X1 < %t.23

// STAGE22X-DAG: udoncl.static_tensors
// OWNERSHIP: "udonhl.global"() {{.*}}initial_value = 0 : i32,{{.*}}storage_type = !udonhl.ptr<0>, sym_name = "__udon_onnx_operator_scratch"
// OWNERSHIP: "udonhl.global"() {{.*}}initial_value = 0 : i32,{{.*}}storage_type = i32, sym_name = "__udon_onnx_operator_scratch_owned"
// OWNERSHIP-LABEL: func.func @udononnxGeneratedCreate(
// OWNERSHIP: %[[CREATE0:[^ ]+]] = udonhl.address_of @__udon_onnx_operator_scratch_owned
// OWNERSHIP: "udonhl.store"({{.*}}, %[[CREATE0]])
// OWNERSHIP-LABEL: func.func @udononnxGeneratedDispose(
// OWNERSHIP: %[[FREE0:[^ ]+]] = udonhl.address_of @__udon_onnx_operator_scratch_owned
// OWNERSHIP: %[[OWNED0:[^ ]+]] = "udonhl.load"(%[[FREE0]])
// OWNERSHIP: arith.cmpi ne, %[[OWNED0]],
// ACCUMULATION-LABEL: func.func @udononnxGeneratedRun(
// ACCUMULATION: %[[ADDR:[^ ]+]] = udonhl.address_of @__udon_onnx_operator_scratch
// ACCUMULATION-NEXT: %[[SCRATCH_HANDLE:[^ ]+]] = "udonhl.load"(%[[ADDR]])
// ACCUMULATION: call @udonclResolvePhysicalBuffer(%[[SCRATCH_HANDLE]], %[[SLOT:[^ )]+]])
// ACCUMULATION: %[[PARTIAL:[^ ]+]] = "udonhl.load"(%[[SLOT]])
// ACCUMULATION-NEXT: %[[I0C0:[^ ]+]] = arith.constant 1 : i32
// ACCUMULATION-NEXT: %[[I0C1:[^ ]+]] = arith.constant 256 : i32
// ACCUMULATION-NEXT: %[[I0C2:[^ ]+]] = arith.constant 256 : i32
// ACCUMULATION-NEXT: %[[I0C3:[^ ]+]] = arith.constant 1 : i32
// ACCUMULATION-NEXT: %[[I0C4:[^ ]+]] = arith.constant 8 : i32
// ACCUMULATION-NEXT: %[[I0C5:[^ ]+]] = arith.constant 0 : i32
// ACCUMULATION-NEXT: call @__vrc_opencl_dispatch_udononnx_matmul_nbits_q4({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, [[OUTPUT:%[^,]+]], %[[PARTIAL]], %[[I0C0]], %[[I0C1]], %[[I0C2]], %[[I0C3]], %[[I0C4]], %[[I0C5]])
// ACCUMULATION: %[[I1C0:[^ ]+]] = arith.constant 1 : i32
// ACCUMULATION-NEXT: %[[I1C1:[^ ]+]] = arith.constant 256 : i32
// ACCUMULATION-NEXT: %[[I1C2:[^ ]+]] = arith.constant 256 : i32
// ACCUMULATION-NEXT: %[[I1C3:[^ ]+]] = arith.constant 0 : i32
// ACCUMULATION-NEXT: %[[I1C4:[^ ]+]] = arith.constant 1 : i32
// ACCUMULATION-NEXT: %[[I1C5:[^ ]+]] = arith.constant 8 : i32
// ACCUMULATION-NEXT: call @__vrc_opencl_dispatch_udononnx_matmul_nbits_q4({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[PARTIAL]], [[OUTPUT]], %[[I1C0]], %[[I1C1]], %[[I1C2]], %[[I1C3]], %[[I1C4]], %[[I1C5]])
// STAGE23X-DAG: udoncl.onnx_device_graph = true
// STAGE23X-DAG: udoncl.onnx_device_unsupported = []
// STAGE23X-DAG: @__udon_onnx_operator_scratch
// STAGE23X-DAG: storage_type = !udonhl.ptr<0>
// STAGE23X-DAG: initial_value = 0 : i32
// STAGE23X-DAG: storage_type = i32
// STAGE23X-DAG: call @__vrc_opencl_buffer_copy
// STAGE23X-DAG: call @__vrc_opencl_await
// STAGE23X1-COUNT-2: arith.constant 524288 : i32

#packed = loc("Initializer_packed")
#scales = loc("Initializer_scales")
module {
  func.func @main_graph(%activation: tensor<1x256xf32> {onnx.name = "activation"})
      -> tensor<1x256xf32> {
    %packed = "onnx.Constant"() {
      value = dense<136> : tensor<256x8x16xui8>
    } : () -> tensor<256x8x16xui8> loc(#packed)
    %scales = "onnx.Constant"() {
      value = dense<0.5> : tensor<256x8xf32>
    } : () -> tensor<256x8xf32> loc(#scales)
    %output = "onnx.Custom"(%activation, %packed, %scales)
        <{function_name = "MatMulNBits"}>
        {K = 256 : si64, N = 256 : si64, bits = 4 : si64,
         block_size = 32 : si64, domain_name = "com.microsoft"} :
        (tensor<1x256xf32>, tensor<256x8x16xui8>, tensor<256x8xf32>)
        -> tensor<1x256xf32>
    "onnx.Return"(%output) : (tensor<1x256xf32>) -> ()
  }
}
