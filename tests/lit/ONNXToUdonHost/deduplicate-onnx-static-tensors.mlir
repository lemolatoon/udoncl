// RUN: %vrc-opt --udoncl-externalize-onnx-initializers --udoncl-externalize-onnx-graph-constants --udoncl-deduplicate-onnx-static-tensors --split-input-file %s | %FileCheck %s

// Static tensors whose payloads are byte-identical share one resource. A
// static tensor resource is its row-major bytes as little-endian words, the
// same for every element type and shape, so each declaration keeps the type
// its users read and only its resource id moves to the first tensor with
// those bytes. Here `head` (a 2x2x2 view of the `embed` bytes) and a folded
// graph constant share the resource of `embed`; `scale_copy` (the same type)
// and `scale_bits` (the same bytes as int32) share the resource of `scale`.
// `other` has bytes of its own. The surviving resources are renumbered
// contiguously from zero in their original order.

// CHECK: module attributes {udoncl.static_tensors = [{
// CHECK-SAME: id = 0 : i32
// CHECK-SAME: name = "embed"
// CHECK-SAME: id = 1 : i32
// CHECK-SAME: name = "scale"
// CHECK-SAME: id = 2 : i32
// CHECK-SAME: name = "other", sha256 = "{{[0-9a-f]+}}", shape = array<i64: 2>, symbol = "__udoncl_static_tensor_5"}]}
// CHECK-DAG: func.func private @__udoncl_static_tensor_0() -> tensor<2x4xi8> attributes {udoncl.static_tensor = {{{.*}}, id = 0 : i32, {{.*}}name = "embed"
// CHECK-DAG: func.func private @__udoncl_static_tensor_1() -> tensor<2xf32> attributes {udoncl.static_tensor = {{{.*}}, id = 1 : i32, {{.*}}name = "scale"
// CHECK-DAG: func.func private @__udoncl_static_tensor_2() -> tensor<2x2x2xi8> attributes {udoncl.static_tensor = {{{.*}}data = dense<{{.*}}> : tensor<2x2x2xi8>, {{.*}}id = 0 : i32, {{.*}}name = "head"
// CHECK-DAG: func.func private @__udoncl_static_tensor_3() -> tensor<2xf32> attributes {udoncl.static_tensor = {{{.*}}, id = 1 : i32, {{.*}}name = "scale_copy"
// CHECK-DAG: func.func private @__udoncl_static_tensor_4() -> tensor<2xi32> attributes {udoncl.static_tensor = {{{.*}}data_type = "int32", id = 1 : i32, {{.*}}name = "scale_bits"
// CHECK-DAG: func.func private @__udoncl_static_tensor_5() -> tensor<2xf32> attributes {udoncl.static_tensor = {{{.*}}, id = 2 : i32, {{.*}}name = "other"
// CHECK-DAG: func.func private @__udoncl_static_tensor_6() -> tensor<8xi8> attributes {udoncl.static_tensor = {{{.*}}, id = 0 : i32, {{.*}}name = "constant_6"
// CHECK-LABEL: func.func @main_graph
// CHECK: call @__udoncl_static_tensor_0()
// CHECK: call @__udoncl_static_tensor_1()
// CHECK: call @__udoncl_static_tensor_2()
// CHECK: call @__udoncl_static_tensor_3()
// CHECK: call @__udoncl_static_tensor_4()
// CHECK: call @__udoncl_static_tensor_5()
// CHECK: call @__udoncl_static_tensor_6()
module {
  func.func @main_graph()
      -> (tensor<2x4xi8>, tensor<2xf32>, tensor<2x2x2xi8>, tensor<2xf32>,
          tensor<2xi32>, tensor<2xf32>, tensor<8xi8>) {
    %embed = onnx.Constant dense<[[1, 2, 3, 4], [5, 6, 7, 8]]> : tensor<2x4xi8> loc(#embed)
    %scale = onnx.Constant dense<[0.5, 0.25]> : tensor<2xf32> loc(#scale)
    %head = onnx.Constant dense<[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]> : tensor<2x2x2xi8> loc(#head)
    %scale_copy = onnx.Constant dense<[0.5, 0.25]> : tensor<2xf32> loc(#scale_copy)
    // 0x3F000000 and 0x3E800000: the float32 bits of 0.5 and 0.25.
    %scale_bits = onnx.Constant dense<[1056964608, 1048576000]> : tensor<2xi32> loc(#scale_bits)
    %other = onnx.Constant dense<[0.5, 0.5]> : tensor<2xf32> loc(#other)
    %folded = arith.constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xi8>
    return %embed, %scale, %head, %scale_copy, %scale_bits, %other, %folded
        : tensor<2x4xi8>, tensor<2xf32>, tensor<2x2x2xi8>, tensor<2xf32>,
          tensor<2xi32>, tensor<2xf32>, tensor<8xi8>
  }
}

#embed = loc("Initializer_embed")
#scale = loc("Initializer_scale")
#head = loc("Initializer_head")
#scale_copy = loc("Initializer_scale_copy")
#scale_bits = loc("Initializer_scale_bits")
#other = loc("Initializer_other")

// -----

// Without duplicates nothing changes: every resource keeps its id.

// CHECK: module attributes {udoncl.static_tensors = [{
// CHECK-SAME: id = 0 : i32
// CHECK-SAME: name = "first"
// CHECK-SAME: id = 1 : i32
// CHECK-SAME: name = "second"
// CHECK-SAME: id = 2 : i32
// CHECK-SAME: name = "constant_2"
// CHECK-DAG: func.func private @__udoncl_static_tensor_0() -> tensor<2xf32> attributes {udoncl.static_tensor = {{{.*}}, id = 0 : i32,
// CHECK-DAG: func.func private @__udoncl_static_tensor_1() -> tensor<2xf32> attributes {udoncl.static_tensor = {{{.*}}, id = 1 : i32,
// CHECK-DAG: func.func private @__udoncl_static_tensor_2() -> tensor<2xf32> attributes {udoncl.static_tensor = {{{.*}}, id = 2 : i32,
module {
  func.func @main_graph() -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) {
    %first = onnx.Constant dense<[1.0, 2.0]> : tensor<2xf32> loc(#first)
    %second = onnx.Constant dense<[2.0, 1.0]> : tensor<2xf32> loc(#second)
    %folded = arith.constant dense<[3.0, 4.0]> : tensor<2xf32>
    return %first, %second, %folded : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
  }
}

#first = loc("Initializer_first")
#second = loc("Initializer_second")
