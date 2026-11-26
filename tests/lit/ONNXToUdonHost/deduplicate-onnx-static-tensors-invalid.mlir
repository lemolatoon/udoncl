// RUN: %vrc-opt --udoncl-deduplicate-onnx-static-tensors --split-input-file --verify-diagnostics %s

// Deduplication renumbers the resources the externalization passes record.

// expected-error @below {{static tensor deduplication requires ONNX initializer externalization}}
module {
  func.func @main_graph() -> tensor<2xf32> {
    %value = arith.constant dense<[1.0, 2.0]> : tensor<2xf32>
    return %value : tensor<2xf32>
  }
}

// -----

// Candidates with equal hashes are compared byte for byte, so an
// externalized payload needs the directory that holds it.

// expected-error @below {{static tensor 1 has no inline data and no static data directory holds its payload}}
module attributes {udoncl.static_tensors = [
    {alignment = 1 : i64, byte_length = 8192 : i64,
     byte_strides = array<i64: 1>, data_type = "int8", id = 0 : i32,
     layout = "row_major_contiguous", name = "a", sha256 = "00",
     shape = array<i64: 8192>, symbol = "__udoncl_static_tensor_0"},
    {alignment = 1 : i64, byte_length = 8192 : i64,
     byte_strides = array<i64: 1>, data_type = "int8", id = 1 : i32,
     layout = "row_major_contiguous", name = "b", sha256 = "00",
     shape = array<i64: 8192>, symbol = "__udoncl_static_tensor_1"}]} {
}

// -----

// Every declaration reads a recorded resource.

module attributes {udoncl.static_tensors = []} {
  // expected-error @below {{static tensor declaration reads unrecorded resource 3}}
  func.func private @__udoncl_static_tensor_3() -> tensor<2xf32> attributes {
      udoncl.static_tensor = {alignment = 4 : i64, byte_length = 8 : i64,
        byte_strides = array<i64: 4>, data = dense<[1.0, 2.0]> : tensor<2xf32>,
        data_type = "float32", id = 3 : i32, layout = "row_major_contiguous",
        name = "a", sha256 = "00", shape = array<i64: 2>,
        symbol = "__udoncl_static_tensor_3"}}
}
