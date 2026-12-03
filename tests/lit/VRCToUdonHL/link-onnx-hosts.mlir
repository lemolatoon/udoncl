// RUN: %vrc-opt --split-input-file --vrc-link-onnx-hosts %s | %FileCheck %s

// Two ONNX Hosts link into one. Each model's definitions, internal globals,
// kernel module and synthesized dispatches take its name as a suffix; the
// external declarations both use are kept once. Each model's registry
// entry carries its graph_id, and the generated dispatchers call the model
// of a graph_id (the model of an index for GetModel) with graph_id 0.
// The second model's static tensors follow the first's, and remember the
// model and id their bytes come from.
// CHECK-LABEL: module attributes {
// CHECK-SAME: udoncl.mutable_buffer_bytes = array<i64: 64, 32, 16>
// CHECK-SAME: udoncl.mutable_handle_capacity = 3 : i64
// CHECK-SAME: udoncl.onnx_bindings = [{inputs = [{name = "x"}], model_index = 0 : i32, model_name = "text", outputs = []}, {inputs = [{name = "y"}], model_index = 1 : i32, model_name = "unet", outputs = []}]
// CHECK-SAME: udoncl.onnx_device_graph = false
// CHECK-SAME: udoncl.onnx_device_unsupported = ["Erf", "Mod"]
// CHECK-SAME: udoncl.onnx_host_finalized
// CHECK-SAME: udoncl.onnx_host_source_cleaned
// CHECK-SAME: udoncl.onnx_lowering = "library-calls-v2"
// CHECK-SAME: udoncl.onnx_operator_counts = {Add = 3 : i64, Conv = 1 : i64, Erf = 1 : i64}
// CHECK-SAME: udoncl.static_tensors = [
// CHECK-SAME: {byte_length = 4 : i64, id = 0 : i32, name = "text.w", source_id = 0 : i32, source_model = 0 : i32, symbol = "__udoncl_static_tensor_0"}
// CHECK-SAME: {byte_length = 8 : i64, id = 1 : i32, name = "text.b", source_id = 1 : i32, source_model = 0 : i32, symbol = "__udoncl_static_tensor_1"}
// CHECK-SAME: {byte_length = 12 : i64, id = 2 : i32, name = "unet.w", source_id = 0 : i32, source_model = 1 : i32, symbol = "__udoncl_static_tensor_2"}
// CHECK-NOT: udoncl.onnx_binding =
// CHECK-NOT: udoncl.onnx_model_name
// CHECK-NOT: udoncl.dimension_bounds
// CHECK: sym_name = "__udon_onnx_model_storage__text"
// CHECK: func.func @udononnxGeneratedGetModel__text(
// CHECK: udonhl.address_of @__udon_onnx_model_storage__text
// CHECK: func.func private @clFlush(!udonhl.ptr<0>) -> i32
// CHECK: func.func @udononnxGeneratedRun__text(%{{.*}}: i32, %{{.*}}: !udonhl.ptr<0>) -> i32 attributes {vrc.async_effect = "may_suspend"}
// CHECK: call @__vrc_opencl_static_tensor(%{{.*}}, %{{.*}})
// CHECK: call @__vrc_opencl_static_tensor(%{{.*}}, %{{.*}})
// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0__text(
// CHECK: gpu.module @udononnx_fused_kernels__text
// CHECK: func.func private @__vrc_opencl_dispatch_udononnx_fused_0__text(i32) -> i32 attributes {vrc.synthesized_dispatch = @udononnx_fused_kernels__text::@udononnx_fused_0}
// CHECK: initial_value = array<i8: 0, 0, 0, 0, 1, 0, 0, 0, 7>
// CHECK-SAME: sym_name = "__udon_onnx_model_storage__unet"
// CHECK: func.func @udononnxGeneratedGetModel__unet(
// CHECK: udonhl.address_of @__udon_onnx_model_storage__unet
// CHECK-NOT: func.func private @clFlush
// CHECK: func.func @udononnxGeneratedRun__unet(
// CHECK: %[[UNET0:.*]] = arith.constant 2 : i32
// CHECK-NEXT: call @__vrc_opencl_static_tensor(%[[UNET0]], %{{.*}})
// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0__unet(
// CHECK: gpu.module @udononnx_fused_kernels__unet
// CHECK: func.func private @__vrc_opencl_dispatch_udononnx_fused_0__unet(i32) -> i32 attributes {vrc.synthesized_dispatch = @udononnx_fused_kernels__unet::@udononnx_fused_0}
// CHECK-NOT: @udononnxGeneratedGetModelCount__
// CHECK: func.func @udononnxGeneratedGetModelCount() -> i32 {
// CHECK-NEXT: %[[COUNT:.*]] = arith.constant 2 : i32
// CHECK-NEXT: return %[[COUNT]] : i32
// CHECK: func.func @udononnxGeneratedGetModel(%[[INDEX:.*]]: i32, %[[MODEL:.*]]: !udonhl.ptr<0>) -> i32 {
// CHECK: cf.switch %[[INDEX]] : i32, [
// CHECK-NEXT: default: ^[[NONE:bb[0-9]+]],
// CHECK-NEXT: 0: ^[[FIRST:bb[0-9]+]],
// CHECK-NEXT: 1: ^[[SECOND:bb[0-9]+]]
// CHECK: ^[[FIRST]]:
// CHECK: call @udononnxGeneratedGetModel__text(%{{.*}}, %[[MODEL]])
// CHECK: ^[[SECOND]]:
// CHECK: call @udononnxGeneratedGetModel__unet(%{{.*}}, %[[MODEL]])
// CHECK: ^[[NONE]]:
// CHECK-NEXT: %[[INVALID:.*]] = arith.constant 1 : i32
// CHECK-NEXT: return %[[INVALID]] : i32
// CHECK: func.func @udononnxGeneratedRun(%[[GRAPH:.*]]: i32, %[[QUEUE:.*]]: !udonhl.ptr<0>) -> i32 attributes {vrc.async_effect = "may_suspend"} {
// CHECK: cf.switch %[[GRAPH]] : i32, [
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[TEXT:.*]] = call @udononnxGeneratedRun__text(%[[ZERO]], %[[QUEUE]])
// CHECK-NEXT: return %[[TEXT]] : i32
// CHECK: %[[ZERO1:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[UNET:.*]] = call @udononnxGeneratedRun__unet(%[[ZERO1]], %[[QUEUE]])
// CHECK-NEXT: return %[[UNET]] : i32
module {
  module attributes {
    udoncl.dimension_bounds = {sequence = 8 : i64},
    udoncl.mutable_buffer_bytes = array<i64: 64>,
    udoncl.mutable_handle_capacity = 1 : i64,
    udoncl.onnx_binding = {inputs = [{name = "x"}], model_index = 0 : i32, model_name = "text", outputs = []},
    udoncl.onnx_device_graph = true,
    udoncl.onnx_device_unsupported = [],
    udoncl.onnx_host_finalized,
    udoncl.onnx_host_source_cleaned,
    udoncl.onnx_lowering = "library-calls-v2",
    udoncl.onnx_model_name = "text",
    udoncl.onnx_operator_counts = {Add = 2 : i64, Erf = 1 : i64},
    udoncl.static_tensors = [{byte_length = 4 : i64, id = 0 : i32, name = "text.w", symbol = "__udoncl_static_tensor_0"}, {byte_length = 8 : i64, id = 1 : i32, name = "text.b", symbol = "__udoncl_static_tensor_1"}]
  } {
    "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 7>, linkage = "internal", storage_type = !llvm.array<9 x i8>, sym_name = "__udon_onnx_model_storage"}> : () -> ()
    func.func @udononnxGeneratedGetModelCount() -> i32 {
      %c1 = arith.constant 1 : i32
      return %c1 : i32
    }
    func.func @udononnxGeneratedGetModel(%index: i32, %model: !udonhl.ptr<0>) -> i32 {
      %0 = udonhl.address_of @__udon_onnx_model_storage : <0>
      "udonhl.store"(%0, %model) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
      %c0 = arith.constant 0 : i32
      return %c0 : i32
    }
    func.func private @clFlush(!udonhl.ptr<0>) -> i32
    func.func private @__vrc_opencl_static_tensor(i32, i32) -> i32
    func.func @udononnxGeneratedRun(%graph: i32, %queue: !udonhl.ptr<0>) -> i32 attributes {vrc.async_effect = "may_suspend"} {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %c4 = arith.constant 4 : i32
      %0 = call @clFlush(%queue) : (!udonhl.ptr<0>) -> i32
      %1 = call @__vrc_opencl_static_tensor(%c0, %c4) : (i32, i32) -> i32
      %2 = call @__vrc_opencl_static_tensor(%c1, %c4) : (i32, i32) -> i32
      %3 = call @__vrc_opencl_dispatch_udononnx_fused_0(%1) : (i32) -> i32
      return %3 : i32
    }
    gpu.module @udononnx_fused_kernels {
      gpu.func @udononnx_fused_0(%arg0: memref<4xf32>) kernel {
        gpu.return
      }
    }
    func.func private @__vrc_opencl_dispatch_udononnx_fused_0(i32) -> i32 attributes {vrc.synthesized_dispatch = @udononnx_fused_kernels::@udononnx_fused_0}
  }
  module attributes {
    udoncl.mutable_buffer_bytes = array<i64: 32, 16>,
    udoncl.mutable_handle_capacity = 2 : i64,
    udoncl.onnx_binding = {inputs = [{name = "y"}], model_index = 0 : i32, model_name = "unet", outputs = []},
    udoncl.onnx_device_graph = false,
    udoncl.onnx_device_unsupported = ["Erf", "Mod"],
    udoncl.onnx_host_finalized,
    udoncl.onnx_host_source_cleaned,
    udoncl.onnx_lowering = "library-calls-v2",
    udoncl.onnx_model_name = "unet",
    udoncl.onnx_operator_counts = {Add = 1 : i64, Conv = 1 : i64},
    udoncl.static_tensors = [{byte_length = 12 : i64, id = 0 : i32, name = "unet.w", symbol = "__udoncl_static_tensor_0"}]
  } {
    "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, initial_value = array<i8: 0, 0, 0, 0, 0, 0, 0, 0, 7>, linkage = "internal", storage_type = !llvm.array<9 x i8>, sym_name = "__udon_onnx_model_storage"}> : () -> ()
    func.func @udononnxGeneratedGetModelCount() -> i32 {
      %c1 = arith.constant 1 : i32
      return %c1 : i32
    }
    func.func @udononnxGeneratedGetModel(%index: i32, %model: !udonhl.ptr<0>) -> i32 {
      %0 = udonhl.address_of @__udon_onnx_model_storage : <0>
      "udonhl.store"(%0, %model) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
      %c0 = arith.constant 0 : i32
      return %c0 : i32
    }
    func.func private @clFlush(!udonhl.ptr<0>) -> i32
    func.func private @__vrc_opencl_static_tensor(i32, i32) -> i32
    func.func @udononnxGeneratedRun(%graph: i32, %queue: !udonhl.ptr<0>) -> i32 attributes {vrc.async_effect = "may_suspend"} {
      %c0 = arith.constant 0 : i32
      %c12 = arith.constant 12 : i32
      %0 = call @clFlush(%queue) : (!udonhl.ptr<0>) -> i32
      %1 = call @__vrc_opencl_static_tensor(%c0, %c12) : (i32, i32) -> i32
      %2 = call @__vrc_opencl_dispatch_udononnx_fused_0(%1) : (i32) -> i32
      return %2 : i32
    }
    gpu.module @udononnx_fused_kernels {
      gpu.func @udononnx_fused_0(%arg0: memref<4xf32>) kernel {
        gpu.return
      }
    }
    func.func private @__vrc_opencl_dispatch_udononnx_fused_0(i32) -> i32 attributes {vrc.synthesized_dispatch = @udononnx_fused_kernels::@udononnx_fused_0}
  }
}

// -----

// One ONNX Host stays as it is: its operations and attributes move into the
// enclosing module.
// CHECK-LABEL: module attributes {
// CHECK-SAME: udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "only", outputs = []}
// CHECK-SAME: udoncl.onnx_model_name = "only"
// CHECK-NEXT: func.func @udononnxGeneratedGetModelCount() -> i32
// CHECK-NOT: module
module {
  module attributes {
    udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "only", outputs = []},
    udoncl.onnx_model_name = "only"
  } {
    func.func @udononnxGeneratedGetModelCount() -> i32 {
      %c1 = arith.constant 1 : i32
      return %c1 : i32
    }
  }
}

// -----

// A module without nested modules is unchanged.
// CHECK-LABEL: module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "model", outputs = []}}
// CHECK-NEXT: func.func @udononnxGeneratedGetModelCount() -> i32
module attributes {udoncl.onnx_binding = {inputs = [], model_index = 0 : i32, model_name = "model", outputs = []}} {
  func.func @udononnxGeneratedGetModelCount() -> i32 {
    %c1 = arith.constant 1 : i32
    return %c1 : i32
  }
}
