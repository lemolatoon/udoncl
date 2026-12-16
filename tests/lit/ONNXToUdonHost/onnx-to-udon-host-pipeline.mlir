// RUN: %vrc-opt --udoncl-infer-onnx-shapes --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host '--one-shot-bufferize=bufferize-function-boundaries copy-before-write' %s > %t.0
// RUN: %FileCheck %s --check-prefix=STAGE0X '--implicit-check-not=onnx.Add' '--implicit-check-not=onnx.Return' '--implicit-check-not=tensor<' < %t.0
// RUN: %vrc-opt --udoncl-infer-onnx-shapes --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host %s > %t.1
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %t.1 > %t.2
// RUN: %FileCheck %s --check-prefix=STAGE2X '--implicit-check-not=func.func @udon_onnx_session_write_input_float' '--implicit-check-not=func.func @udon_onnx_session_run' '--implicit-check-not=func.func @udon_onnx_session_read_output_float' '--implicit-check-not=udononnxGeneratedEnqueueInitialize' '--implicit-check-not=udononnxGeneratedEnqueueRun' '--implicit-check-not=call @udononnxBindingInitializeTensorMetadata' '--implicit-check-not=call @udononnxBindingInitializeModel' '--implicit-check-not=func.func private @udononnxBindingInitializeTensorMetadata' '--implicit-check-not=func.func private @udononnxBindingInitializeModel' '--implicit-check-not=vrc.static_public_resource_binding' '--implicit-check-not=resource_source = "call_allocation"' '--implicit-check-not=udononnxSession' '--implicit-check-not=__udon_onnx_resolved_' '--implicit-check-not=call @clWaitForEvents' < %t.2
// RUN: %FileCheck %s --check-prefix=STAGE2X1 < %t.2
// RUN: %FileCheck %s --check-prefix=STAGE2X2 < %t.2

// STAGE0X-DAG: udon.onnx.provider = "udonatenAdd"
// STAGE0X-DAG: call @__udon_onnx_add_0
// STAGE0X-DAG: return %
// STAGE0X-DAG: memref<1x4xf32
// STAGE0X-DAG: udon.onnx.provider = "udononnxMatMulNBits"
// STAGE0X-DAG: memref<1x4x16xf32
// STAGE0X-DAG: udon.onnx.provider = "udonatenRmsNorm"
// STAGE0X-DAG: memref<1x4x8xf32
// STAGE2X-DAG: func.func @udononnxGeneratedCreate
// STAGE2X-DAG: func.func @udononnxGeneratedDispose
// STAGE2X-DAG: func.func @udononnxGeneratedGetModelCount
// STAGE2X-DAG: udonhl.store
// STAGE2X-DAG: arith.cmpi ne
// STAGE2X-DAG: func.func @udononnxGeneratedBindMemory
// STAGE2X-DAG: func.func @udononnxGeneratedRun
// STAGE2X-DAG: call @udonclResolvePhysicalBuffer
// STAGE2X-DAG: call @clEnqueueMarkerWithWaitList
// STAGE2X-DAG: call @__vrc_opencl_dispatch_udondnn_large_op_tensor
// STAGE2X-DAG: udoncl.onnx_lowering = "library-calls-v2"
// STAGE2X-DAG: udoncl.onnx_device_graph = true
// STAGE2X-DAG: udoncl.onnx_device_unsupported = []
// STAGE2X-DAG: udoncl.onnx_operator_counts
// STAGE2X-DAG: logical_bytes
// STAGE2X-DAG: capacity_bytes
// STAGE2X-DAG: udoncl.mutable_handle_capacity
// STAGE2X-DAG: vrc.buffer_view_layout
// STAGE2X-DAG: count = 0 : i32
// STAGE2X1-COUNT-1: call @clFlush
// STAGE2X1-NOT: call @clFlush
// STAGE2X2-COUNT-3: vrc.buffer_view_layout
// STAGE2X2-NOT: vrc.buffer_view_layout
// STAGE2X-DAG: sym_name = "__udon_onnx_input_metadata"{{.*}}vrc.buffer_view_layout = {count = 0 : i32

module {
  func.func @main_graph(%left: tensor<1x4xf32>, %right: tensor<1x4xf32>) -> tensor<1x4xf32> {
    %sum = "onnx.Add"(%left, %right) : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xf32>
    "onnx.Return"(%sum) : (tensor<1x4xf32>) -> ()
  }
  func.func @matmul_nbits(%a: tensor<1x4x8xf32>, %b: tensor<2x1x16xui8>,
                        %scales: tensor<2xf32>) {
  %0 = "onnx.Custom"(%a, %b, %scales) <{function_name = "MatMulNBits"}>
      {K = 8 : si64, N = 16 : si64, bits = 4 : si64,
       block_size = 32 : si64, domain_name = "com.microsoft"} :
      (tensor<1x4x8xf32>, tensor<2x1x16xui8>, tensor<2xf32>) -> tensor<*xf32>
    "onnx.Return"() : () -> ()
  }
  func.func @rms_norm(%input: tensor<1x4x8xf32>, %weight: tensor<8xf32>,
                      %epsilon: tensor<f32>) -> tensor<*xf32> {
    %0 = "onnx.Custom"(%input, %weight, %epsilon)
        <{function_name = "RmsNorm"}>
        {domain_name = "com.lemolatoon.udoncl"} :
        (tensor<1x4x8xf32>, tensor<8xf32>, tensor<f32>) -> tensor<*xf32>
    "onnx.Return"(%0) : (tensor<*xf32>) -> ()
  }
}
