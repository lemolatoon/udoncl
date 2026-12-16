// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %FileCheck --implicit-check-not=EnqueueRun --implicit-check-not=__udon_onnx_resolved --implicit-check-not=udononnxSession %s
// RUN: %vrc-opt --udoncl-validate-onnx-host-graph --udoncl-plan-onnx-host-graph --udoncl-materialize-onnx-host-globals --udoncl-materialize-onnx-host-model-registry --udoncl-attach-onnx-host-metadata --udoncl-finalize-onnx-host --udoncl-cleanup-onnx-host-source --canonicalize %s | %vrc-opt --vrc-assign-synthesized-kernel-ids=first-id=4096 --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=PROVEN

// The decoder attention layer of tests/native/onnx/onnx_bounded_kv_fixture.py
// with a past bounded by 8, as udoncl-lower-onnx-to-host leaves it. The
// fused kernels index at the largest extents and take the value of `past`
// (and the pitch of every bound graph input or output they read or write)
// as i32 scalars after their buffers:
//
// - present = Concat(past, new) is written with the pitch of its binding;
//   the split between past and new is the run-time extent of past. The key
//   and the value share the kernel.
// - The padding of the mask and the scaled transposed keys are dense at
//   their run-time extents (past + 1).
// - The Softmax of the masked scores loops to the run-time extent.
// - Every element past the extent is written as zero without a Load.

module attributes {udoncl.dimension_bounds = {past = 8 : i64}, udoncl.static_tensors = [{alignment = 8 : i64, byte_length = 16 : i64, byte_strides = array<i64: 8>, data = dense<[1, 2]> : tensor<2xi64>, data_type = "int64", id = 0 : i32, layout = "row_major_contiguous", name = "axes12", sha256 = "0c730b69905c5ef7a4ca5269f72365400bde2dd2c04eaf9bbb3d1c4a265a0131", shape = array<i64: 2>, symbol = "__udoncl_static_tensor_0"}, {alignment = 8 : i64, byte_length = 8 : i64, byte_strides = array<i64: 8>, data = dense<2> : tensor<1xi64>, data_type = "int64", id = 1 : i32, layout = "row_major_contiguous", name = "axis2", sha256 = "d86e8112f3c4c4442126f8e9f44f16867da487f29052bf91b810457db34209a4", shape = array<i64: 1>, symbol = "__udoncl_static_tensor_1"}, {alignment = 4 : i64, byte_length = 4 : i64, byte_strides = array<i64>, data = dense<0.000000e+00> : tensor<f32>, data_type = "float32", id = 2 : i32, layout = "row_major_contiguous", name = "zero_f", sha256 = "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119", shape = array<i64>, symbol = "__udoncl_static_tensor_2"}, {alignment = 4 : i64, byte_length = 4 : i64, byte_strides = array<i64>, data = dense<-3.40282347E+38> : tensor<f32>, data_type = "float32", id = 3 : i32, layout = "row_major_contiguous", name = "minimum", sha256 = "abc4c4e7eee2ce04c6be04358adf5b3d0958255a80f712a8b6d4f4fdda588276", shape = array<i64>, symbol = "__udoncl_static_tensor_3"}, {alignment = 4 : i64, byte_length = 4 : i64, byte_strides = array<i64: 4>, data = dense<0.353553385> : tensor<1xf32>, data_type = "float32", id = 4 : i32, layout = "row_major_contiguous", name = "scale", sha256 = "948945eecf4a060f48a79e9fadcd501373212c7f5be4fa5ac1ac216f2469c043", shape = array<i64: 1>, symbol = "__udoncl_static_tensor_4"}, {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 4, 1, -1]> : tensor<4xi64>, data_type = "int64", id = 5 : i32, layout = "row_major_contiguous", name = "constant_5", sha256 = "f8dccb543ca24ad0ec8623fa64850870fbbc24e1cc6386ab48b83c13d5e6e1e3", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_5"}, {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 2, 8, -1]> : tensor<4xi64>, data_type = "int64", id = 6 : i32, layout = "row_major_contiguous", name = "constant_6", sha256 = "69ab83c9ffbc3afe8146b18ff9449e950cc6cc0a7e46704221096c4eae1d473a", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_6"}, {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 2, 2, 8]> : tensor<4xi64>, data_type = "int64", id = 7 : i32, layout = "row_major_contiguous", name = "constant_7", sha256 = "59e91993208899d9b8d9efef07985ca0cb5501e4102a2ee171e2400563be14d2", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_7"}, {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 4, 1, 8]> : tensor<4xi64>, data_type = "int64", id = 8 : i32, layout = "row_major_contiguous", name = "constant_8", sha256 = "d0c11622b8faeaa610ceae725b6248a15780351089ed9e9e8ca9c1df5b053fc8", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_8"}, {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 2, -1, 8]> : tensor<4xi64>, data_type = "int64", id = 9 : i32, layout = "row_major_contiguous", name = "constant_9", sha256 = "697db339253d888318acd46ff8a987195f780b25cbbb9fa4c290309fc55fb374", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_9"}, {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 2, 2, -1]> : tensor<4xi64>, data_type = "int64", id = 10 : i32, layout = "row_major_contiguous", name = "constant_10", sha256 = "b7312c61889e933702dc514f87fe31a4f46405bb1590b3e3e02444cc3227a436", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_10"}, {alignment = 4 : i64, byte_length = 36 : i64, byte_strides = array<i64: 36, 36, 36, 4>, data = dense<[[[[0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00]]]]> : tensor<1x1x1x9xf32>, data_type = "float32", id = 11 : i32, layout = "row_major_contiguous", name = "constant_11", sha256 = "547c37fa58ab578ed56a6c23a1fa743d21436988329a85e7b10efba3eeb8b67d", shape = array<i64: 1, 1, 1, 9>, symbol = "__udoncl_static_tensor_11"}]} {
  func.func private @__udon_onnx_reshape_21(tensor<1x2x2x8xf32>, tensor<4xi64>) -> tensor<1x4x1x8xf32> attributes {udon.onnx.operation = "Reshape", udon.onnx.provider = "udononnxReshape"}
  func.func private @__udon_onnx_matmul_20(tensor<1x2x2x?xf32>, tensor<1x2x?x8xf32>) -> tensor<1x2x2x8xf32> attributes {udon.onnx.operation = "MatMul", udon.onnx.provider = "udonblasSgemm"}
  func.func private @__udon_onnx_reshape_19(tensor<1x2x1x?x8xf32>, tensor<4xi64>) -> tensor<1x2x?x8xf32> attributes {udon.onnx.operation = "Reshape", udon.onnx.provider = "udononnxReshape"}
  func.func private @__udon_onnx_reshape_18(tensor<1x4x1x?xf32>, tensor<4xi64>) -> tensor<1x2x2x?xf32> attributes {udon.onnx.operation = "Reshape", udon.onnx.provider = "udononnxReshape"}
  func.func private @__udon_onnx_softmax_17(tensor<1x4x1x?xf32>) -> tensor<1x4x1x?xf32> attributes {udon.onnx.operation = "Softmax", udon.onnx.provider = "udondnnSoftmaxForward"}
  func.func private @__udon_onnx_add_16(tensor<1x4x1x?xf32>, tensor<1x1x1x?xf32>) -> tensor<1x4x1x?xf32> attributes {udon.onnx.operation = "Add", udon.onnx.provider = "udonatenAdd"}
  func.func private @__udon_onnx_reshape_15(tensor<1x2x2x?xf32>, tensor<4xi64>) -> tensor<1x4x1x?xf32> attributes {udon.onnx.operation = "Reshape", udon.onnx.provider = "udononnxReshape"}
  func.func private @__udon_onnx_matmul_14(tensor<1x2x2x8xf32>, tensor<1x2x8x?xf32>) -> tensor<1x2x2x?xf32> attributes {udon.onnx.operation = "MatMul", udon.onnx.provider = "udonblasSgemm"}
  func.func private @__udon_onnx_reshape_13(tensor<1x2x1x8x?xf32>, tensor<4xi64>) -> tensor<1x2x8x?xf32> attributes {udon.onnx.operation = "Reshape", udon.onnx.provider = "udononnxReshape"}
  func.func private @__udon_onnx_reshape_12(tensor<1x4x1x8xf32>, tensor<4xi64>) -> tensor<1x2x2x8xf32> attributes {udon.onnx.operation = "Reshape", udon.onnx.provider = "udononnxReshape"}
  func.func private @__udon_onnx_mul_11(tensor<1x2x1x8x?xf32>, tensor<1xf32>) -> tensor<1x2x1x8x?xf32> attributes {udon.onnx.operation = "Mul", udon.onnx.provider = "udonatenMul"}
  func.func private @__udon_onnx_transpose_10(tensor<1x2x1x?x8xf32>) -> tensor<1x2x1x8x?xf32> attributes {udon.onnx.operation = "Transpose", udon.onnx.provider = "udononnxTranspose"}
  func.func private @__udon_onnx_unsqueeze_9(tensor<1x2x?x8xf32>, tensor<1xi64>) -> tensor<1x2x1x?x8xf32> attributes {udon.onnx.operation = "Unsqueeze", udon.onnx.provider = "udononnxUnsqueeze"}
  func.func private @__udon_onnx_unsqueeze_8(tensor<1x2x?x8xf32>, tensor<1xi64>) -> tensor<1x2x1x?x8xf32> attributes {udon.onnx.operation = "Unsqueeze", udon.onnx.provider = "udononnxUnsqueeze"}
  func.func private @__udon_onnx_where_7(tensor<1x1x1x?xi1>, tensor<f32>, tensor<1x1x1x?xf32>) -> tensor<1x1x1x?xf32> attributes {udon.onnx.operation = "Where", udon.onnx.provider = "udononnxWhere"}
  func.func private @__udon_onnx_equal_6(tensor<1x1x1x?xf32>, tensor<f32>) -> tensor<1x1x1x?xi1> attributes {udon.onnx.operation = "Equal", udon.onnx.provider = "udononnxEqual"}
  func.func private @__udon_onnx_add_5(tensor<1x1x1x?xf32>, tensor<1x1x1x?xf32>) -> tensor<1x1x1x?xf32> attributes {udon.onnx.operation = "Add", udon.onnx.provider = "udonatenAdd"}
  func.func private @__udon_onnx_cast_4(tensor<1x1x1x?xi64>) -> tensor<1x1x1x?xf32> attributes {udon.onnx.operation = "Cast", udon.onnx.provider = "udononnxCast"}
  func.func private @__udon_onnx_unsqueeze_3(tensor<1x?xi64>, tensor<2xi64>) -> tensor<1x1x1x?xi64> attributes {udon.onnx.operation = "Unsqueeze", udon.onnx.provider = "udononnxUnsqueeze"}
  func.func private @__udon_onnx_boundedprefix_2(tensor<1x1x1x9xf32>) -> tensor<1x1x1x?xf32> attributes {udon.onnx.domain = "com.lemolatoon.udoncl", udon.onnx.operation = "BoundedPrefix", udon.onnx.provider = "udononnxBoundedPrefix"}
  func.func private @__udon_onnx_concat_1(tensor<1x2x?x8xf32>, tensor<1x2x1x8xf32>) -> tensor<1x2x?x8xf32> attributes {udon.onnx.operation = "Concat", udon.onnx.provider = "udononnxConcat"}
  func.func private @__udon_onnx_concat_0(tensor<1x2x?x8xf32>, tensor<1x2x1x8xf32>) -> tensor<1x2x?x8xf32> attributes {udon.onnx.operation = "Concat", udon.onnx.provider = "udononnxConcat"}
  func.func private @__udoncl_static_tensor_11() -> tensor<1x1x1x9xf32> attributes {udoncl.static_tensor = {alignment = 4 : i64, byte_length = 36 : i64, byte_strides = array<i64: 36, 36, 36, 4>, data = dense<[[[[0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00, -0.000000e+00]]]]> : tensor<1x1x1x9xf32>, data_type = "float32", id = 11 : i32, layout = "row_major_contiguous", name = "constant_11", sha256 = "547c37fa58ab578ed56a6c23a1fa743d21436988329a85e7b10efba3eeb8b67d", shape = array<i64: 1, 1, 1, 9>, symbol = "__udoncl_static_tensor_11"}}
  func.func private @__udoncl_static_tensor_10() -> tensor<4xi64> attributes {udoncl.static_tensor = {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 2, 2, -1]> : tensor<4xi64>, data_type = "int64", id = 10 : i32, layout = "row_major_contiguous", name = "constant_10", sha256 = "b7312c61889e933702dc514f87fe31a4f46405bb1590b3e3e02444cc3227a436", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_10"}}
  func.func private @__udoncl_static_tensor_9() -> tensor<4xi64> attributes {udoncl.static_tensor = {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 2, -1, 8]> : tensor<4xi64>, data_type = "int64", id = 9 : i32, layout = "row_major_contiguous", name = "constant_9", sha256 = "697db339253d888318acd46ff8a987195f780b25cbbb9fa4c290309fc55fb374", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_9"}}
  func.func private @__udoncl_static_tensor_8() -> tensor<4xi64> attributes {udoncl.static_tensor = {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 4, 1, 8]> : tensor<4xi64>, data_type = "int64", id = 8 : i32, layout = "row_major_contiguous", name = "constant_8", sha256 = "d0c11622b8faeaa610ceae725b6248a15780351089ed9e9e8ca9c1df5b053fc8", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_8"}}
  func.func private @__udoncl_static_tensor_7() -> tensor<4xi64> attributes {udoncl.static_tensor = {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 2, 2, 8]> : tensor<4xi64>, data_type = "int64", id = 7 : i32, layout = "row_major_contiguous", name = "constant_7", sha256 = "59e91993208899d9b8d9efef07985ca0cb5501e4102a2ee171e2400563be14d2", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_7"}}
  func.func private @__udoncl_static_tensor_6() -> tensor<4xi64> attributes {udoncl.static_tensor = {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 2, 8, -1]> : tensor<4xi64>, data_type = "int64", id = 6 : i32, layout = "row_major_contiguous", name = "constant_6", sha256 = "69ab83c9ffbc3afe8146b18ff9449e950cc6cc0a7e46704221096c4eae1d473a", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_6"}}
  func.func private @__udoncl_static_tensor_5() -> tensor<4xi64> attributes {udoncl.static_tensor = {alignment = 8 : i64, byte_length = 32 : i64, byte_strides = array<i64: 8>, data = dense<[1, 4, 1, -1]> : tensor<4xi64>, data_type = "int64", id = 5 : i32, layout = "row_major_contiguous", name = "constant_5", sha256 = "f8dccb543ca24ad0ec8623fa64850870fbbc24e1cc6386ab48b83c13d5e6e1e3", shape = array<i64: 4>, symbol = "__udoncl_static_tensor_5"}}
  func.func private @__udoncl_static_tensor_4() -> tensor<1xf32> attributes {udoncl.static_tensor = {alignment = 4 : i64, byte_length = 4 : i64, byte_strides = array<i64: 4>, data = dense<0.353553385> : tensor<1xf32>, data_type = "float32", id = 4 : i32, layout = "row_major_contiguous", name = "scale", sha256 = "948945eecf4a060f48a79e9fadcd501373212c7f5be4fa5ac1ac216f2469c043", shape = array<i64: 1>, symbol = "__udoncl_static_tensor_4"}}
  func.func private @__udoncl_static_tensor_3() -> tensor<f32> attributes {udoncl.static_tensor = {alignment = 4 : i64, byte_length = 4 : i64, byte_strides = array<i64>, data = dense<-3.40282347E+38> : tensor<f32>, data_type = "float32", id = 3 : i32, layout = "row_major_contiguous", name = "minimum", sha256 = "abc4c4e7eee2ce04c6be04358adf5b3d0958255a80f712a8b6d4f4fdda588276", shape = array<i64>, symbol = "__udoncl_static_tensor_3"}}
  func.func private @__udoncl_static_tensor_2() -> tensor<f32> attributes {udoncl.static_tensor = {alignment = 4 : i64, byte_length = 4 : i64, byte_strides = array<i64>, data = dense<0.000000e+00> : tensor<f32>, data_type = "float32", id = 2 : i32, layout = "row_major_contiguous", name = "zero_f", sha256 = "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119", shape = array<i64>, symbol = "__udoncl_static_tensor_2"}}
  func.func private @__udoncl_static_tensor_1() -> tensor<1xi64> attributes {udoncl.static_tensor = {alignment = 8 : i64, byte_length = 8 : i64, byte_strides = array<i64: 8>, data = dense<2> : tensor<1xi64>, data_type = "int64", id = 1 : i32, layout = "row_major_contiguous", name = "axis2", sha256 = "d86e8112f3c4c4442126f8e9f44f16867da487f29052bf91b810457db34209a4", shape = array<i64: 1>, symbol = "__udoncl_static_tensor_1"}}
  func.func private @__udoncl_static_tensor_0() -> tensor<2xi64> attributes {udoncl.static_tensor = {alignment = 8 : i64, byte_length = 16 : i64, byte_strides = array<i64: 8>, data = dense<[1, 2]> : tensor<2xi64>, data_type = "int64", id = 0 : i32, layout = "row_major_contiguous", name = "axes12", sha256 = "0c730b69905c5ef7a4ca5269f72365400bde2dd2c04eaf9bbb3d1c4a265a0131", shape = array<i64: 2>, symbol = "__udoncl_static_tensor_0"}}
  func.func @main_graph(%arg0: tensor<1x4x1x8xf32> {onnx.dim_params = "0:batch,2:sequence", onnx.name = "query"}, %arg1: tensor<1x2x1x8xf32> {onnx.dim_params = "0:batch,2:sequence", onnx.name = "key"}, %arg2: tensor<1x2x1x8xf32> {onnx.dim_params = "0:batch,2:sequence", onnx.name = "value"}, %arg3: tensor<1x?xi64> {onnx.dim_params = "0:batch,1:past + 1", onnx.name = "attention_mask", udoncl.dim_exprs = [{axis = 1 : i64, offset = 1 : i64, symbol = "past"}]}, %arg4: tensor<1x2x?x8xf32> {onnx.dim_params = "0:batch,2:past", onnx.name = "past_key", udoncl.dim_exprs = [{axis = 2 : i64, offset = 0 : i64, symbol = "past"}]}, %arg5: tensor<1x2x?x8xf32> {onnx.dim_params = "0:batch,2:past", onnx.name = "past_value", udoncl.dim_exprs = [{axis = 2 : i64, offset = 0 : i64, symbol = "past"}]}) -> (tensor<1x4x1x8xf32> {onnx.dim_params = "0:batch,2:sequence", onnx.name = "attention"}, tensor<1x2x?x8xf32> {onnx.dim_params = "0:batch,2:past + 1", onnx.name = "present_key"}, tensor<1x2x?x8xf32> {onnx.dim_params = "0:batch,2:past + 1", onnx.name = "present_value"}) attributes {udoncl.onnx_host_source} {
    %0 = call @__udoncl_static_tensor_5() : () -> tensor<4xi64>
    %1 = call @__udoncl_static_tensor_6() : () -> tensor<4xi64>
    %2 = call @__udoncl_static_tensor_7() : () -> tensor<4xi64>
    %3 = call @__udoncl_static_tensor_8() : () -> tensor<4xi64>
    %4 = call @__udoncl_static_tensor_9() : () -> tensor<4xi64>
    %5 = call @__udoncl_static_tensor_10() : () -> tensor<4xi64>
    %6 = call @__udoncl_static_tensor_0() : () -> tensor<2xi64>
    %7 = call @__udoncl_static_tensor_1() : () -> tensor<1xi64>
    %8 = call @__udoncl_static_tensor_2() : () -> tensor<f32>
    %9 = call @__udoncl_static_tensor_3() : () -> tensor<f32>
    %10 = call @__udoncl_static_tensor_4() : () -> tensor<1xf32>
    %11 = call @__udon_onnx_concat_0(%arg4, %arg1) {udon.onnx.attributes = {axis = 2 : si64, onnx_node_name = "/fixture/present_key"}, udon.onnx.result_dim_expr = {axis = 2 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x2x?x8xf32>, tensor<1x2x1x8xf32>) -> tensor<1x2x?x8xf32>
    %12 = call @__udon_onnx_concat_1(%arg5, %arg2) {udon.onnx.attributes = {axis = 2 : si64, onnx_node_name = "/fixture/present_value"}, udon.onnx.result_dim_expr = {axis = 2 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x2x?x8xf32>, tensor<1x2x1x8xf32>) -> tensor<1x2x?x8xf32>
    %13 = call @__udoncl_static_tensor_11() : () -> tensor<1x1x1x9xf32>
    %14 = call @__udon_onnx_boundedprefix_2(%13) {udon.onnx.attributes = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x1x1x9xf32>) -> tensor<1x1x1x?xf32>
    %15 = call @__udon_onnx_unsqueeze_3(%arg3, %6) {udon.onnx.attributes = {onnx_node_name = "/fixture/mask4"}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x?xi64>, tensor<2xi64>) -> tensor<1x1x1x?xi64>
    %16 = call @__udon_onnx_cast_4(%15) {udon.onnx.attributes = {onnx_node_name = "/fixture/mask4_f", saturate = 1 : si64, to = f32}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x1x1x?xi64>) -> tensor<1x1x1x?xf32>
    %17 = call @__udon_onnx_add_5(%14, %16) {udon.onnx.attributes = {onnx_node_name = "/fixture/padded"}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x1x1x?xf32>, tensor<1x1x1x?xf32>) -> tensor<1x1x1x?xf32>
    %18 = call @__udon_onnx_equal_6(%17, %8) {udon.onnx.attributes = {onnx_node_name = "/fixture/padding"}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x1x1x?xf32>, tensor<f32>) -> tensor<1x1x1x?xi1>
    %19 = call @__udon_onnx_where_7(%18, %9, %14) {udon.onnx.attributes = {onnx_node_name = "/fixture/masked"}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x1x1x?xi1>, tensor<f32>, tensor<1x1x1x?xf32>) -> tensor<1x1x1x?xf32>
    %20 = call @__udon_onnx_unsqueeze_8(%11, %7) {udon.onnx.attributes = {onnx_node_name = "/fixture/key_unsqueezed"}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x2x?x8xf32>, tensor<1xi64>) -> tensor<1x2x1x?x8xf32>
    %21 = call @__udon_onnx_unsqueeze_9(%12, %7) {udon.onnx.attributes = {onnx_node_name = "/fixture/value_unsqueezed"}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x2x?x8xf32>, tensor<1xi64>) -> tensor<1x2x1x?x8xf32>
    %22 = call @__udon_onnx_transpose_10(%20) {udon.onnx.attributes = {perm = [0, 1, 2, 4, 3]}, udon.onnx.result_dim_expr = {axis = 4 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x2x1x?x8xf32>) -> tensor<1x2x1x8x?xf32>
    %23 = call @__udon_onnx_mul_11(%22, %10) {udon.onnx.attributes = {}, udon.onnx.result_dim_expr = {axis = 4 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x2x1x8x?xf32>, tensor<1xf32>) -> tensor<1x2x1x8x?xf32>
    %24 = call @__udon_onnx_reshape_12(%arg0, %2) {udon.onnx.attributes = {allowzero = 0 : si64}} : (tensor<1x4x1x8xf32>, tensor<4xi64>) -> tensor<1x2x2x8xf32>
    %25 = call @__udon_onnx_reshape_13(%23, %1) {udon.onnx.attributes = {allowzero = 0 : si64}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x2x1x8x?xf32>, tensor<4xi64>) -> tensor<1x2x8x?xf32>
    %26 = call @__udon_onnx_matmul_14(%24, %25) {udon.onnx.attributes = {onnx_node_name = "/fixture/scores"}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x2x2x8xf32>, tensor<1x2x8x?xf32>) -> tensor<1x2x2x?xf32>
    %27 = call @__udon_onnx_reshape_15(%26, %0) {udon.onnx.attributes = {allowzero = 0 : si64}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x2x2x?xf32>, tensor<4xi64>) -> tensor<1x4x1x?xf32>
    %28 = call @__udon_onnx_add_16(%27, %19) {udon.onnx.attributes = {onnx_node_name = "/fixture/masked_scores"}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x4x1x?xf32>, tensor<1x1x1x?xf32>) -> tensor<1x4x1x?xf32>
    %29 = call @__udon_onnx_softmax_17(%28) {udon.onnx.attributes = {axis = -1 : si64, onnx_node_name = "/fixture/probabilities"}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x4x1x?xf32>) -> tensor<1x4x1x?xf32>
    %30 = call @__udon_onnx_reshape_18(%29, %5) {udon.onnx.attributes = {allowzero = 0 : si64}, udon.onnx.result_dim_expr = {axis = 3 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x4x1x?xf32>, tensor<4xi64>) -> tensor<1x2x2x?xf32>
    %31 = call @__udon_onnx_reshape_19(%21, %4) {udon.onnx.attributes = {allowzero = 0 : si64}, udon.onnx.result_dim_expr = {axis = 2 : i64, offset = 1 : i64, symbol = "past"}} : (tensor<1x2x1x?x8xf32>, tensor<4xi64>) -> tensor<1x2x?x8xf32>
    %32 = call @__udon_onnx_matmul_20(%30, %31) {udon.onnx.attributes = {onnx_node_name = "/fixture/attention"}} : (tensor<1x2x2x?xf32>, tensor<1x2x?x8xf32>) -> tensor<1x2x2x8xf32>
    %33 = call @__udon_onnx_reshape_21(%32, %3) {udon.onnx.attributes = {allowzero = 0 : si64}} : (tensor<1x2x2x8xf32>, tensor<4xi64>) -> tensor<1x4x1x8xf32>
    return %33, %11, %12 : tensor<1x4x1x8xf32>, tensor<1x2x?x8xf32>, tensor<1x2x?x8xf32>
  }
}


// past_key and present_key, past_value and present_value are in-place
// Concat pairs. The session run, the only generated run, resolves the bound
// buffers itself and rejects one buffer bound with two pitches.
// CHECK-LABEL: func.func @udononnxGeneratedRun(
// CHECK: udonhl.address_of @__udon_onnx_dimension_0
// CHECK-NEXT: "udonhl.store"
// CHECK-NEXT: %[[SHARED:.*]] = arith.cmpi eq, %{{[0-9]+}}, %{{[0-9]+}} : i32
// CHECK: udonhl.address_of @__udon_onnx_bound_output_pitch_1
// CHECK: udonhl.address_of @__udon_onnx_bound_input_pitch_4
// CHECK: %[[DIFFER:.*]] = arith.cmpi ne
// CHECK: %[[INVALID:.*]] = arith.andi %[[SHARED]], %[[DIFFER]] : i1
// CHECK: cf.cond_br %[[INVALID]], ^[[REJECT:.*]], ^
// CHECK: ^[[REJECT]]:
// CHECK-NEXT: return %c1_i32

// A run writes only the new rows (fused_1, which takes neither the past nor
// its pitch) when the session bound the past and the present to one buffer,
// and the whole present (fused_0) otherwise.
// CHECK: call @clFlush
// CHECK: %[[SAME:.*]] = arith.cmpi eq, %[[PAST:[0-9]+]], %[[PRESENT:[0-9]+]] : i32
// CHECK: cf.cond_br %[[SAME]]
// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_1(%{{.*}}, %[[PRESENT]], %{{.*}}, %{{.*}}) : (i32, i32, i32, i32)
// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(%[[PAST]], %{{.*}}, %[[PRESENT]], %{{.*}}, %{{.*}}, %{{.*}})
// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_1(
// CHECK: call @__vrc_opencl_dispatch_udononnx_fused_0(

// The present: past (pitch %arg4), new, present (pitch %arg5).
// CHECK-LABEL: gpu.func @udononnx_fused_0(%arg0: memref<144xf32>, %arg1: memref<16xf32>, %arg2: memref<8192xf32>, %arg3: i32, %arg4: i32, %arg5: i32)
// CHECK-SAME: vrc.argument_bounds = [{index = 3 : i64, max = 8 : i64, min = 0 : i64}, {index = 4 : i64, max = 9 : i64, min = 0 : i64}, {index = 5 : i64, max = 9 : i64, min = 0 : i64}]
// CHECK: %[[PAST_VALUE:.*]] = arith.minui %arg3, %c8_i32
// CHECK: %[[PRESENT_PITCH:.*]] = arith.minui %arg5, %c9_i32
// CHECK: %[[EXTENT:.*]] = arith.addi %[[PAST_VALUE]], %c1_i32
// CHECK: %[[ROW:.*]] = arith.remui %{{[0-9]+}}, %{{[0-9]+}} : i32
// CHECK: arith.cmpi ult, %[[ROW]], %[[EXTENT]]
// CHECK: scf.if
// CHECK: arith.cmpi ult, %[[ROW]], %[[PAST_VALUE]]
// CHECK: memref.load %arg0
// CHECK: } else {
// CHECK: memref.load %arg1

// The in-place present: new, present (pitch %arg3). Only the elements at
// or after the past's extent on the axis store, a row (8 words) at a time.
// CHECK-LABEL: gpu.func @udononnx_fused_1(%arg0: memref<16xf32>, %arg1: memref<8192xf32>, %arg2: i32, %arg3: i32)
// CHECK-SAME: vrc.output_granule = 8 : i64
// CHECK: %[[PAST_VALUE:.*]] = arith.minui %arg2, %c8_i32
// CHECK: %[[ROW:.*]] = arith.remui %{{[0-9]+}}, %{{[0-9]+}} : i32
// CHECK: %[[AFTER:.*]] = arith.cmpi uge, %{{.*}}, %[[PAST_VALUE]] : i32
// CHECK: %[[KEEP:.*]] = arith.andi %{{.*}}, %[[AFTER]] : i1
// CHECK: scf.if %[[KEEP]] {
// CHECK: memref.load %arg0
// CHECK-NOT: memref.load
// CHECK: memref.store %{{.*}}, %arg1
// CHECK-NEXT: }
// CHECK-NEXT: gpu.return

// The Softmax loops over past + 1 elements.
// CHECK-LABEL: gpu.func @udononnx_fused_4(
// CHECK: %[[LIMIT:.*]] = arith.addi %{{.*}}, %c1_i32
// CHECK: scf.while
// CHECK: arith.cmpi ult, %{{.*}}, %[[LIMIT]]

// PROVEN-COUNT-5: vrc.gather_proven
