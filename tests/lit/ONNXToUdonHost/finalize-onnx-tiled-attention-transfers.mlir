// RUN: %vrc-opt --udoncl-infer-onnx-shapes '--udoncl-split-onnx-oversized-batched-products=device-cost-budget=3000000 emit-loop-plans=true device-texel-format=rgba32_float' --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-lower-onnx-to-host --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source %s > %t
// RUN: %FileCheck %s --check-prefix=PLAN < %t
// RUN: %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels --vrc-lower-gather-device %t | %FileCheck %s

// The budget gives the reusable tile 16 rows of five words. Its window
// at base 8160 spans the 8192-word row boundary of the input buffer.
// PLAN-LABEL: func.func @udononnxGeneratedRun(
// PLAN: [[LIMIT:%[^ ]+]] = arith.constant 128 : i32
// PLAN-NEXT: arith.cmpi ult, [[ORDINAL:%[0-9]+]], [[LIMIT]]
// PLAN: [[STRIDE:%[^ ]+]] = arith.constant 80 : i32
// PLAN: [[OFFSET:%[0-9]+]] = arith.muli [[ORDINAL]], [[STRIDE]] : i32
// PLAN-NEXT: {{.*}}call @__vrc_opencl_dispatch_udononnx_attention_window_10240_80_10160({{.*}}, [[OFFSET]])
// PLAN: [[NEXT:%[0-9]+]] = arith.addi [[ORDINAL]],
// PLAN-NEXT: cf.br ^{{bb[0-9]+}}([[NEXT]] : i32)
// PLAN: call @__vrc_opencl_dispatch_udononnx_attention_tile_2_0(
// PLAN: call @__vrc_opencl_dispatch_udononnx_attention_tile_2_1(
// PLAN: call @__vrc_opencl_dispatch_udononnx_attention_tile_2_2(
// PLAN: call @__vrc_opencl_dispatch_udononnx_attention_tile_2_3(
// PLAN-NOT: call @__vrc_opencl_dispatch_udononnx_attention_tile_2_
// PLAN: gpu.func @udononnx_attention_window_10240_80_10160(
// PLAN-SAME: vrc.argument_bounds = [{index = 2 : i64, max = 10160 : i64, min = 0 : i64}]
// PLAN-NOT: gpu.func @udononnx_attention_window_10240_80_10160(
// PLAN: gpu.func @udononnx_attention_concat_64_64(

// CHECK-LABEL: "vrcgpu.kernel"() <{argument_kinds = ["buffer", "buffer", "i32"], entry_name = "udononnx_attention_window_10240_80_10160"
// CHECK: arg_index = 2 : i32, binding = 2 : i32, kind = "uniform", sym_name = "arg2", value_type = i32
// CHECK: [[BASE:%[^ ]+]] = "vrcgpu.uniform_load"() <{resource = @arg2}> : () -> i32
// CHECK: [[LIMIT:%[^ ]+]] = arith.constant 10160 : i32
// CHECK-NEXT: [[BOUNDED:%[^ ]+]] = arith.minui [[BASE]], [[LIMIT]] : i32
// CHECK-NEXT: arith.addi {{.*}}, [[BOUNDED]] : i32
// CHECK: vrcgpu.word_load @arg0[%{{.*}}] {element_count = 10240 : i32, row_pitch = 8192 : i32}
// CHECK: vrc.gather_proven
// CHECK-SAME: vrc.texel_format = "rgba32_float", vrc.texture_shape = array<i32: 80, 1>
// CHECK-LABEL: "vrcgpu.kernel"() <{argument_kinds = ["buffer", "buffer", "buffer"], entry_name = "udononnx_attention_concat_64_64"
// CHECK: vrcgpu.word_load @arg0[%{{.*}}] {element_count = 64 : i32, row_pitch = 8192 : i32}
// CHECK: vrcgpu.word_load @arg1[%{{.*}}] {element_count = 64 : i32, row_pitch = 8192 : i32}
// CHECK: vrc.gather_proven
// CHECK-SAME: vrc.texel_format = "rgba32_float", vrc.texture_shape = array<i32: 128, 1>

module attributes {vrc.texel_format = "rgba32_float", vrc.texture_shape = array<i32: 8192, 16>} {
  func.func @main_graph(
      %query: tensor<1x2048x5xf32>,
      %key: tensor<1x5x1024xf32>,
      %value: tensor<1x1024x4xf32>) -> tensor<1x2048x4xf32> {
    %scores = "onnx.MatMul"(%query, %key) : (tensor<1x2048x5xf32>, tensor<1x5x1024xf32>) -> tensor<1x2048x1024xf32>
    %probability = "onnx.Softmax"(%scores) {axis = -1 : si64} : (tensor<1x2048x1024xf32>) -> tensor<1x2048x1024xf32>
    %result = "onnx.MatMul"(%probability, %value) : (tensor<1x2048x1024xf32>, tensor<1x1024x4xf32>) -> tensor<1x2048x4xf32>
    "onnx.Return"(%result) : (tensor<1x2048x4xf32>) -> ()
  }
}
