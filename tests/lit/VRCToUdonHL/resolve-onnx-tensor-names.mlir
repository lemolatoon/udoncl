// RUN: %vrc-opt --split-input-file --vrc-resolve-onnx-tensor-names %s | %FileCheck %s

// A bind whose name is a constant string (or a constant offset into one)
// binds the graph input or output of that name by its index, of the model
// of the session; a run and a release name that model too.
// CHECK-LABEL: func.func @Initialize
// CHECK: %[[INDEX0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[MODEL0:.*]] = arith.constant 2 : i32
// CHECK-NEXT: call @udononnxBindInputAt(%arg0, %[[MODEL0]], %[[INDEX0]], %arg1, %{{.*}}, %arg2, %arg2)
// CHECK: %[[INDEX1:.*]] = arith.constant 1 : i32
// CHECK-NEXT: %[[MODEL1:.*]] = arith.constant 2 : i32
// CHECK-NEXT: call @udononnxBindInputAt(%arg0, %[[MODEL1]], %[[INDEX1]], %arg1,
// CHECK: %[[OUTPUT0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[MODEL2:.*]] = arith.constant 2 : i32
// CHECK-NEXT: call @udononnxBindOutputAt(%arg0, %[[MODEL2]], %[[OUTPUT0]], %arg1,
// CHECK: %[[MODEL3:.*]] = arith.constant 2 : i32
// CHECK-NEXT: call @udononnxRunAt(%arg0, %[[MODEL3]]) : (!udonhl.ptr<0>, i32) -> i32
// CHECK: %[[MODEL4:.*]] = arith.constant 2 : i32
// CHECK-NEXT: call @udononnxReleaseSessionAt(%arg0, %[[MODEL4]]) : (!udonhl.ptr<0>, i32) -> i32
// CHECK-NOT: call @udononnxBindInput(
// CHECK-NOT: call @udononnxBindOutput(
// CHECK-NOT: call @udononnxRun(
// CHECK-NOT: call @udononnxReleaseSession(
// CHECK-DAG: func.func private @udononnxBindInputAt(!udonhl.ptr<0>, i32, i32, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
// CHECK-DAG: func.func private @udononnxBindOutputAt(
// CHECK-DAG: func.func private @udononnxRunAt(!udonhl.ptr<0>, i32) -> i32
// CHECK-DAG: func.func private @udononnxReleaseSessionAt(!udonhl.ptr<0>, i32) -> i32
module attributes {
  udoncl.onnx_binding = {
    inputs = [{index = 0 : i32, name = "input_ids"}, {index = 1 : i32, name = "past_key_values.0.key"}],
    model_index = 2 : i32,
    outputs = [{index = 0 : i32, name = "logits"}]
  }
} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 105, 110, 112, 117, 116, 95, 105, 100, 115, 0>, linkage = "internal", storage_type = !llvm.array<10 x i8>, sym_name = "input_ids"}> : () -> ()
  // "xpast_key_values.0.key": the name starts one byte in.
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 120, 112, 97, 115, 116, 95, 107, 101, 121, 95, 118, 97, 108, 117, 101, 115, 46, 48, 46, 107, 101, 121, 0>, linkage = "internal", storage_type = !llvm.array<23 x i8>, sym_name = "past"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 108, 111, 103, 105, 116, 115, 0>, linkage = "internal", storage_type = !llvm.array<7 x i8>, sym_name = "logits"}> : () -> ()
  func.func private @udononnxBindInput(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @udononnxBindOutput(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @udononnxRun(!udonhl.ptr<0>) -> i32
  func.func private @udononnxReleaseSession(!udonhl.ptr<0>) -> i32
  func.func @Initialize(%session: !udonhl.ptr<0>, %memory: !udonhl.ptr<0>, %dims: !udonhl.ptr<0>) attributes {udoncl.export} {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %ids = udonhl.address_of @input_ids : <0>
    %0 = func.call @udononnxBindInput(%session, %ids, %memory, %c2, %dims, %dims) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %past_base = udonhl.address_of @past : <0>
    %past = "udonhl.ptr_add"(%past_base, %c1) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    %1 = func.call @udononnxBindInput(%session, %past, %memory, %c2, %dims, %dims) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %logits = udonhl.address_of @logits : <0>
    %2 = func.call @udononnxBindOutput(%session, %logits, %memory, %c2, %dims, %dims) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %3 = func.call @udononnxRun(%session) : (!udonhl.ptr<0>) -> i32
    %4 = func.call @udononnxReleaseSession(%session) : (!udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// Without ONNX binding metadata nothing changes.
// CHECK-LABEL: func.func @Initialize
// CHECK: call @udononnxBindInput(
module {
  func.func private @udononnxBindInput(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @Initialize(%session: !udonhl.ptr<0>, %c: i32) attributes {udoncl.export} {
    %0 = func.call @udononnxBindInput(%session, %session, %session, %c, %session, %session) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    return
  }
}

// -----

// In a Host of several models every bind, run and release names the model
// whose udononnxCreateSession created the session into the variable it is
// loaded from, and binds that model's tensors.
// CHECK-LABEL: func.func @Initialize
// CHECK: %[[UNET:.*]] = "udonhl.load"
// CHECK: %[[VAE:.*]] = "udonhl.load"
// CHECK: %[[LATENT:.*]] = arith.constant 0 : i32
// CHECK-NEXT: %[[MODEL1:.*]] = arith.constant 1 : i32
// CHECK-NEXT: call @udononnxBindInputAt(%[[VAE]], %[[MODEL1]], %[[LATENT]],
// CHECK: %[[SAMPLE:.*]] = arith.constant 1 : i32
// CHECK-NEXT: %[[MODEL0:.*]] = arith.constant 0 : i32
// CHECK-NEXT: call @udononnxBindInputAt(%[[UNET]], %[[MODEL0]], %[[SAMPLE]],
// CHECK: %[[ACTIVE:.*]] = arith.constant 0 : i32
// CHECK-NEXT: call @udononnxRunAt(%[[UNET]], %[[ACTIVE]])
// CHECK: %[[RELEASE:.*]] = arith.constant 1 : i32
// CHECK-NEXT: call @udononnxReleaseSessionAt(%[[VAE]], %[[RELEASE]])
module attributes {
  udoncl.onnx_bindings = [
    {inputs = [{index = 0 : i32, name = "timestep"}, {index = 1 : i32, name = "sample"}], model_index = 0 : i32, model_name = "unet", outputs = []},
    {inputs = [{index = 0 : i32, name = "latent"}], model_index = 1 : i32, model_name = "vae", outputs = []}
  ]
} {
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 108, 97, 116, 101, 110, 116, 0>, linkage = "internal", storage_type = !llvm.array<7 x i8>, sym_name = "latent"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 1 : i64, constant, initial_value = array<i8: 115, 97, 109, 112, 108, 101, 0>, linkage = "internal", storage_type = !llvm.array<7 x i8>, sym_name = "sample"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "unet_session"}> : () -> ()
  "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "vae_session"}> : () -> ()
  func.func private @udononnxCreateSessionAt(!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
  func.func private @udononnxBindInput(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func private @udononnxRun(!udonhl.ptr<0>) -> i32
  func.func private @udononnxReleaseSession(!udonhl.ptr<0>) -> i32
  func.func @Initialize(%context: !udonhl.ptr<0>, %memory: !udonhl.ptr<0>, %dims: !udonhl.ptr<0>) attributes {udoncl.export} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %unet_cell = udonhl.address_of @unet_session : <0>
    %vae_cell = udonhl.address_of @vae_session : <0>
    %0 = func.call @udononnxCreateSessionAt(%context, %context, %c0, %unet_cell) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
    %1 = func.call @udononnxCreateSessionAt(%context, %context, %c1, %vae_cell) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>) -> i32
    %unet = "udonhl.load"(%unet_cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %vae = "udonhl.load"(%vae_cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %latent = udonhl.address_of @latent : <0>
    %2 = func.call @udononnxBindInput(%vae, %latent, %memory, %c2, %dims, %dims) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %sample = udonhl.address_of @sample : <0>
    %3 = func.call @udononnxBindInput(%unet, %sample, %memory, %c2, %dims, %dims) : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>, i32, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %4 = func.call @udononnxRun(%unet) : (!udonhl.ptr<0>) -> i32
    %5 = func.call @udononnxReleaseSession(%vae) : (!udonhl.ptr<0>) -> i32
    return
  }
}
