// RUN: %vrc-opt --udoncl-deduplicate-onnx-static-tensors %s | %FileCheck %s

// Equal hashes are only candidates: two payloads share a resource only when
// their bytes compare equal. These records claim one hash for different
// bytes (as a SHA-256 collision would), so both resources stay; the third
// record has the bytes of the first and joins it.

// CHECK: module attributes {udoncl.static_tensors = [{
// CHECK-SAME: id = 0 : i32
// CHECK-SAME: name = "a"
// CHECK-SAME: id = 1 : i32
// CHECK-SAME: name = "b", sha256 = "00", shape = array<i64: 2>, symbol = "__udoncl_static_tensor_1"}]}
// CHECK-DAG: func.func private @__udoncl_static_tensor_0() -> tensor<2xf32> attributes {udoncl.static_tensor = {{{.*}}, id = 0 : i32,
// CHECK-DAG: func.func private @__udoncl_static_tensor_1() -> tensor<2xf32> attributes {udoncl.static_tensor = {{{.*}}, id = 1 : i32,
// CHECK-DAG: func.func private @__udoncl_static_tensor_2() -> tensor<2xf32> attributes {udoncl.static_tensor = {{{.*}}, id = 0 : i32,
module attributes {udoncl.static_tensors = [
    {alignment = 4 : i64, byte_length = 8 : i64, byte_strides = array<i64: 4>,
     data = dense<[1.0, 2.0]> : tensor<2xf32>, data_type = "float32",
     id = 0 : i32, layout = "row_major_contiguous", name = "a",
     sha256 = "00", shape = array<i64: 2>,
     symbol = "__udoncl_static_tensor_0"},
    {alignment = 4 : i64, byte_length = 8 : i64, byte_strides = array<i64: 4>,
     data = dense<[2.0, 1.0]> : tensor<2xf32>, data_type = "float32",
     id = 1 : i32, layout = "row_major_contiguous", name = "b",
     sha256 = "00", shape = array<i64: 2>,
     symbol = "__udoncl_static_tensor_1"},
    {alignment = 4 : i64, byte_length = 8 : i64, byte_strides = array<i64: 4>,
     data = dense<[1.0, 2.0]> : tensor<2xf32>, data_type = "float32",
     id = 2 : i32, layout = "row_major_contiguous", name = "c",
     sha256 = "00", shape = array<i64: 2>,
     symbol = "__udoncl_static_tensor_2"}]} {
  func.func private @__udoncl_static_tensor_0() -> tensor<2xf32> attributes {
      udoncl.static_tensor = {alignment = 4 : i64, byte_length = 8 : i64,
        byte_strides = array<i64: 4>, data = dense<[1.0, 2.0]> : tensor<2xf32>,
        data_type = "float32", id = 0 : i32, layout = "row_major_contiguous",
        name = "a", sha256 = "00", shape = array<i64: 2>,
        symbol = "__udoncl_static_tensor_0"}}
  func.func private @__udoncl_static_tensor_1() -> tensor<2xf32> attributes {
      udoncl.static_tensor = {alignment = 4 : i64, byte_length = 8 : i64,
        byte_strides = array<i64: 4>, data = dense<[2.0, 1.0]> : tensor<2xf32>,
        data_type = "float32", id = 1 : i32, layout = "row_major_contiguous",
        name = "b", sha256 = "00", shape = array<i64: 2>,
        symbol = "__udoncl_static_tensor_1"}}
  func.func private @__udoncl_static_tensor_2() -> tensor<2xf32> attributes {
      udoncl.static_tensor = {alignment = 4 : i64, byte_length = 8 : i64,
        byte_strides = array<i64: 4>, data = dense<[1.0, 2.0]> : tensor<2xf32>,
        data_type = "float32", id = 2 : i32, layout = "row_major_contiguous",
        name = "c", sha256 = "00", shape = array<i64: 2>,
        symbol = "__udoncl_static_tensor_2"}}
  func.func @main_graph() -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) {
    %a = call @__udoncl_static_tensor_0() : () -> tensor<2xf32>
    %b = call @__udoncl_static_tensor_1() : () -> tensor<2xf32>
    %c = call @__udoncl_static_tensor_2() : () -> tensor<2xf32>
    return %a, %b, %c : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
  }
}
