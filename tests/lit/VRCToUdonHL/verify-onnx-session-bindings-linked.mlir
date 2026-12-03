// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-verify-onnx-session-bindings %s | %FileCheck %s

// In a Host of several models each model's tensors are held in its own
// renamed cells and bound by the calls naming that model; one buffer may be
// bound to the tensors of two models, which run one after the other.
// CHECK-LABEL: module attributes
// CHECK-SAME: vrc.onnx_session_bindings = [{access = "output", index = 0 : i64, model = "unet", resource_id = 0 : i64, tensor = "latent"}, {access = "input", index = 0 : i64, model = "vae", resource_id = 0 : i64, tensor = "latent"}]
module attributes {
  udoncl.onnx_bindings = [
    {inputs = [], model_index = 0 : i32, model_name = "unet", outputs = [{capacity_bytes = 16 : i64, data_type = "float32", dimensions = array<i64: 2, 2>, index = 0 : i32, logical_bytes = 16 : i64, name = "latent", rank = 2 : i32}]},
    {inputs = [{capacity_bytes = 16 : i64, data_type = "float32", dimensions = array<i64: 2, 2>, index = 0 : i32, logical_bytes = 16 : i64, name = "latent", rank = 2 : i32}], model_index = 1 : i32, model_name = "vae", outputs = []}
  ],
  vrc.static_device_global_cell_provenance = {cells = [
    {global = @__udon_onnx_bound_output_0__unet, may_be_null = true, resource_ids = [0 : i32], unknown = false},
    {global = @__udon_onnx_bound_input_0__vae, may_be_null = true, resource_ids = [0 : i32], unknown = false}
  ], schema_version = 1 : i32},
  vrc.static_device_resource_requirements = {resources = [
    {capacity_bytes = 16 : i64, memory_flags = 1 : i64, resource_id = 0 : i32}
  ], schema_version = 1 : i32}
} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, constant, initial_value = array<i8: 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", storage_type = !llvm.array<2 x i64>, sym_name = "dims"}> : () -> ()
  func.func private @udononnxBindInputAt(!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @udononnxBindOutputAt(!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @udononnxRunAt(!udonhl.ptr<0>, i32) -> i32
  func.func @Initialize(%unet: !udonhl.ptr<0>, %vae: !udonhl.ptr<0>, %memory: !udonhl.ptr<0>) attributes {udoncl.export} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %dims = udonhl.address_of @dims : <0>
    %0 = func.call @udononnxBindOutputAt(%unet, %c0, %c0, %memory, %c2, %dims, %dims) : (!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %1 = func.call @udononnxBindInputAt(%vae, %c1, %c0, %memory, %c2, %dims, %dims) : (!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %2 = func.call @udononnxRunAt(%unet, %c0) : (!udonhl.ptr<0>, i32) -> i32
    %3 = func.call @udononnxRunAt(%vae, %c1) : (!udonhl.ptr<0>, i32) -> i32
    return
  }
}

// -----

// A model that runs needs its own binds: those of another model do not
// bind its cells, and the error names the model.
// expected-error @below {{ONNX model "vae" graph input "latent" is never bound; bind a Device buffer to it with udononnxBindInput before udononnxRun}}
module attributes {
  udoncl.onnx_bindings = [
    {inputs = [{capacity_bytes = 16 : i64, data_type = "float32", dimensions = array<i64: 2, 2>, index = 0 : i32, logical_bytes = 16 : i64, name = "latent", rank = 2 : i32}], model_index = 0 : i32, model_name = "unet", outputs = []},
    {inputs = [{capacity_bytes = 16 : i64, data_type = "float32", dimensions = array<i64: 2, 2>, index = 0 : i32, logical_bytes = 16 : i64, name = "latent", rank = 2 : i32}], model_index = 1 : i32, model_name = "vae", outputs = []}
  ],
  vrc.static_device_global_cell_provenance = {cells = [
    {global = @__udon_onnx_bound_input_0__unet, may_be_null = true, resource_ids = [0 : i32], unknown = false},
    {global = @__udon_onnx_bound_input_0__vae, may_be_null = true, resource_ids = [], unknown = false}
  ], schema_version = 1 : i32},
  vrc.static_device_resource_requirements = {resources = [
    {capacity_bytes = 16 : i64, memory_flags = 1 : i64, resource_id = 0 : i32}
  ], schema_version = 1 : i32}
} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 8 : i64, constant, initial_value = array<i8: 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0>, linkage = "internal", storage_type = !llvm.array<2 x i64>, sym_name = "dims"}> : () -> ()
  func.func private @udononnxBindInputAt(!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @udononnxRunAt(!udonhl.ptr<0>, i32) -> i32
  func.func @Initialize(%unet: !udonhl.ptr<0>, %vae: !udonhl.ptr<0>, %memory: !udonhl.ptr<0>) attributes {udoncl.export} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %dims = udonhl.address_of @dims : <0>
    %0 = func.call @udononnxBindInputAt(%unet, %c0, %c0, %memory, %c2, %dims, %dims) : (!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %1 = func.call @udononnxRunAt(%vae, %c1) : (!udonhl.ptr<0>, i32) -> i32
    return
  }
}
