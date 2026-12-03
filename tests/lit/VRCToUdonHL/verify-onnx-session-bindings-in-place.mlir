// RUN: %vrc-opt --vrc-verify-onnx-session-bindings %s | %FileCheck %s

// An in-place Concat pair: the past (a graph input) and the present (the
// Concat result) share one CL_MEM_READ_WRITE buffer with the same layout,
// so the past is the leading block of the present.
// CHECK: vrc.onnx_session_bindings = [{access = "input", index = 0 : i64, resource_id = 0 : i64, tensor = "past"}, {access = "input", index = 1 : i64, resource_id = 1 : i64, tensor = "step"}, {access = "output", index = 0 : i64, resource_id = 0 : i64, tensor = "present"}]
module attributes {
  udoncl.onnx_binding = {
    in_place_concats = [{axis = 1 : i32, input = 0 : i32, output = 0 : i32}],
    inputs = [{capacity_bytes = 28 : i64, data_type = "float32", dimension_bounds = array<i64: 0, 7>, dimension_names = ["", "past"], dimensions = array<i64: 1, -1>, index = 0 : i32, logical_bytes = 28 : i64, name = "past", rank = 2 : i32}, {capacity_bytes = 4 : i64, data_type = "float32", dimensions = array<i64: 1, 1>, index = 1 : i32, logical_bytes = 4 : i64, name = "step", rank = 2 : i32}],
    outputs = [{capacity_bytes = 32 : i64, data_type = "float32", dimension_bounds = array<i64: 0, 8>, dimension_names = ["", "past"], dimensions = array<i64: 1, -1>, index = 0 : i32, logical_bytes = 32 : i64, name = "present", rank = 2 : i32}]
  },
  vrc.static_device_global_cell_provenance = {cells = [
    {global = @__udon_onnx_bound_input_0, may_be_null = true, resource_ids = [0 : i32], unknown = false},
    {global = @__udon_onnx_bound_input_1, may_be_null = true, resource_ids = [1 : i32], unknown = false},
    {global = @__udon_onnx_bound_output_0, may_be_null = true, resource_ids = [0 : i32], unknown = false}
  ], schema_version = 1 : i32},
  vrc.static_device_resource_requirements = {resources = [
    {capacity_bytes = 32 : i64, memory_flags = 1 : i64, resource_id = 0 : i32},
    {capacity_bytes = 4 : i64, memory_flags = 1 : i64, resource_id = 1 : i32}
  ], schema_version = 1 : i32}
} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, constant, initial_value = array<i8: 1, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", storage_type = !llvm.array<2 x i64>, sym_name = "buffer_dims"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, constant, initial_value = array<i8: 1, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", storage_type = !llvm.array<2 x i64>, sym_name = "past_buffer_dims"}> : () -> ()
  func.func private @udononnxBindInputAt(!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @udononnxBindOutputAt(!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @udononnxRunAt(!udonhl.ptr<0>, i32) -> i32
  func.func @Run(%session: !udonhl.ptr<0>, %kv: !udonhl.ptr<0>, %step: !udonhl.ptr<0>, %past_dims: !udonhl.ptr<0>, %present_dims: !udonhl.ptr<0>, %none: !udonhl.ptr<0>) attributes {udoncl.export} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %buffer_dims = udonhl.address_of @buffer_dims : <0>
    %past_buffer_dims = udonhl.address_of @past_buffer_dims : <0>
    %model19 = arith.constant 0 : i32
    %0 = func.call @udononnxBindInputAt(%session, %model19, %c0, %kv, %c2, %past_dims, %past_buffer_dims) : (!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %model20 = arith.constant 0 : i32
    %1 = func.call @udononnxBindInputAt(%session, %model20, %c1, %step, %c2, %none, %none) : (!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %model21 = arith.constant 0 : i32
    %2 = func.call @udononnxBindOutputAt(%session, %model21, %c0, %kv, %c2, %present_dims, %buffer_dims) : (!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %model22 = arith.constant 0 : i32
    %3 = func.call @udononnxRunAt(%session, %model22) : (!udonhl.ptr<0>, i32) -> i32
    return
  }
}
