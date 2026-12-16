// RUN: %vrc-opt --split-input-file --vrc-describe-unity-device-kernels="synthesized-kernel-ids=4096 user-kernel-ids=600,601 user-kernel-names=scale,fill" %s | %FileCheck %s

// A library kernel takes its launch from its dispatch sites and its access
// contract from its library contract: the strided-batched arena SGEMM bounds
// m, n, k, its strides, its batches and its operations.
// A synthesized kernel has no entry. Entries are ordered by kernel id, and a
// description of an earlier run is replaced.

// CHECK-LABEL: module attributes
// CHECK-SAME: vrc.unity_device_kernels = [{argument_bounds = [{index = 3 : i64, max = 16384 : i64, min = 1 : i64}, {index = 4 : i64, max = 16384 : i64, min = 1 : i64}, {index = 5 : i64, max = 8192 : i64, min = 1 : i64}, {index = 6 : i64, max = 131072 : i64, min = 0 : i64}, {index = 7 : i64, max = 131072 : i64, min = 0 : i64}, {index = 8 : i64, max = 16384 : i64, min = 1 : i64}, {index = 9 : i64, max = 16384 : i64, min = 1 : i64}, {index = 10 : i64, max = 1 : i64, min = 0 : i64}, {index = 11 : i64, max = 1 : i64, min = 0 : i64}], argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "f32"], buffer_word_limits = [{buffer_arg = 0 : i64, factors = [3, 5], strided_batch = {count = 9 : i64, stride = 6 : i64}}, {buffer_arg = 1 : i64, factors = [4, 5], strided_batch = {count = 9 : i64, stride = 7 : i64}}, {buffer_arg = 2 : i64, factors = [3, 4, 9]}], fragment_cost = {active = [3, 4, 9], loads = 0 : i64, per_argument = [{index = 5 : i64, loads = 2 : i64}]}, global_offset = [0, 0, 0], global_size = [8192, 2, 1], input_words = [131072, 131072], kernel = "udonblas_arena_sgemm_strided_batched", kernel_id = 237 : i64, local_size = [1, 1, 1], profile = "gather-f32", schema_version = 1 : i64, words = 16384 : i64}]
module attributes {vrc.unity_device_kernels = []} {
  func.func @product(%a: !vrc.buffer, %b: !vrc.buffer, %c: !vrc.buffer) {
    %m = arith.constant 4 : i32
    %k = arith.constant 64 : i32
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %alpha = arith.constant 1.0 : f32
    %desc = vrc.dispatch_desc_create %m, %m, %k, %zero, %zero, %m, %one, %zero, %zero, %alpha {
      kernel_id = 237 : i32,
      scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "f32"]
    } : (i32, i32, i32, i32, i32, i32, i32, i32, i32, f32) -> !vrc.dispatch_desc
    %event = vrc.dispatch %desc(%a, %b, %c) {
      argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "f32"],
      resource_accesses = ["read", "read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 8192, 2, 1>,
      kernel_id = 237 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %fused_desc = vrc.dispatch_desc_create {
      kernel_id = 4096 : i32, scalar_kinds = []
    } : () -> !vrc.dispatch_desc
    %fused = vrc.dispatch %fused_desc(%a, %c) {
      argument_kinds = ["buffer", "buffer"],
      resource_accesses = ["read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 8, 1, 1>,
      kernel_id = 4096 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }
}

// -----

// A user OpenCL C kernel has only its launch; one that reads fewer than two
// buffers is one invocation, not a gather.

// CHECK-LABEL: module attributes
// CHECK-SAME: vrc.unity_device_kernels = [{argument_kinds = ["buffer", "buffer", "i32"], global_offset = [0, 0, 0], global_size = [4, 2, 1], kernel = "scale", kernel_id = 600 : i64, local_size = [1, 1, 1], profile = "gather-f32", schema_version = 1 : i64, words = 8 : i64}, {argument_kinds = ["buffer", "i32"], global_offset = [0, 0, 0], global_size = [1, 1, 1], kernel = "fill", kernel_id = 601 : i64, local_size = [1, 1, 1], schema_version = 1 : i64}]
module {
  func.func @user(%x: !vrc.buffer, %y: !vrc.buffer, %count: i32) {
    %scale_desc = vrc.dispatch_desc_create %count {
      kernel_id = 600 : i32, scalar_kinds = ["i32"]
    } : (i32) -> !vrc.dispatch_desc
    %scale = vrc.dispatch %scale_desc(%x, %y) {
      argument_kinds = ["buffer", "buffer", "i32"],
      resource_accesses = ["read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 4, 2, 1>,
      kernel_id = 600 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %fill_desc = vrc.dispatch_desc_create %count {
      kernel_id = 601 : i32, scalar_kinds = ["i32"]
    } : (i32) -> !vrc.dispatch_desc
    %fill = vrc.dispatch %fill_desc(%y) {
      argument_kinds = ["buffer", "i32"],
      resource_accesses = ["write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 1, 1, 1>,
      kernel_id = 601 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer) -> !vrc.event
    return
  }
}

// -----

// A module without dispatches has an empty description.

// CHECK-LABEL: module attributes {vrc.unity_device_kernels = []}
module {
}

// -----

// A user kernel may read every word of the buffers its launches pass: its
// input_words are their capacities, from the static Device resource
// provenance of the launch calls (operand i + 1 is kernel argument i) and
// the inferred requirements. Its output words stay its NDRange.

// CHECK-LABEL: module attributes
// CHECK-SAME: vrc.unity_device_kernels = [{argument_kinds = ["buffer", "buffer"], global_offset = [0, 0, 0], global_size = [1, 1, 1], input_words = [32000], kernel = "scale", kernel_id = 600 : i64, local_size = [1, 1, 1], profile = "gather-f32", schema_version = 1 : i64, words = 1 : i64}]
module attributes {
  vrc.static_device_resource_requirements = {resources = [
    {capacity_bytes = 128000 : i64, format = "rgba8_unorm", memory_flags = 4 : i64, resource_id = 0 : i32, resource_kind = "allocation", usage = "storage"},
    {capacity_bytes = 4 : i64, format = "rgba8_unorm", memory_flags = 2 : i64, resource_id = 1 : i32, resource_kind = "allocation", usage = "storage"}
  ], schema_version = 1 : i32}
} {
  func.func private @__vrc_enqueue_user_600_2_scale(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @run(%queue: !udonhl.ptr<0>, %logits: !udonhl.ptr<0>, %token: !udonhl.ptr<0>, %x: !vrc.buffer, %y: !vrc.buffer) -> i32 {
    %status = func.call @__vrc_enqueue_user_600_2_scale(%queue, %logits, %token) {vrc.static_device_operand_provenance = [{cases = [{call_path = [], may_be_null = true, resource_ids = [0 : i32], root = @run, unknown = false}], index = 1 : i32}, {cases = [{call_path = [], may_be_null = true, resource_ids = [1 : i32], root = @run, unknown = false}], index = 2 : i32}]} : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %desc = vrc.dispatch_desc_create {
      kernel_id = 600 : i32, scalar_kinds = []
    } : () -> !vrc.dispatch_desc
    %event = vrc.dispatch %desc(%x, %y) {
      argument_kinds = ["buffer", "buffer"],
      resource_accesses = ["read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 1, 1, 1>,
      kernel_id = 600 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return %status : i32
  }
}

// -----

// The axis-0 Gather table bounds are the largest constant table shape its
// sites read, and nothing more: the LFM2 rotary caches are 128000 rows of 32
// words, a 4096000-word table. A fixed floor of the TinyLlama embedding
// width (2048 words) would make the bound 128000 x 2048 words, more than a
// word-texel input can address.

// CHECK-LABEL: module attributes
// CHECK-SAME: vrc.unity_device_kernels = [{argument_bounds = [{index = 3 : i64, max = 16384 : i64, min = 1 : i64}, {index = 4 : i64, max = 32 : i64, min = 1 : i64}, {index = 5 : i64, max = 128000 : i64, min = 1 : i64}, {index = 6 : i64, max = 2 : i64, min = 1 : i64}], argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32"], buffer_word_limits = [{buffer_arg = 1 : i64, ceil_divisor = 4 : i64, factors = [3], scale_factors = [6]}, {buffer_arg = 2 : i64, factors = [3]}], global_offset = [0, 0, 0], global_size = [32, 1, 1], input_words = [4096000, 32768], kernel = "udononnx_gather_axis0_f32", kernel_id = 242 : i64, local_size = [1, 1, 1], profile = "gather-f32", schema_version = 1 : i64, words = 32 : i64}]
module {
  func.func @rotary(%cos: !vrc.buffer, %sin: !vrc.buffer, %positions: !vrc.buffer, %cos_out: !vrc.buffer, %sin_out: !vrc.buffer) {
    %words = arith.constant 32 : i32
    %axis = arith.constant 128000 : i32
    %index_words = arith.constant 2 : i32
    %cos_desc = vrc.dispatch_desc_create %words, %words, %axis, %index_words {
      kernel_id = 242 : i32, scalar_kinds = ["i32", "i32", "i32", "i32"]
    } : (i32, i32, i32, i32) -> !vrc.dispatch_desc
    %cos_event = vrc.dispatch %cos_desc(%cos, %positions, %cos_out) {
      argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32"],
      resource_accesses = ["read", "read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 32, 1, 1>,
      kernel_id = 242 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %sin_desc = vrc.dispatch_desc_create %words, %words, %axis, %index_words {
      kernel_id = 242 : i32, scalar_kinds = ["i32", "i32", "i32", "i32"]
    } : (i32, i32, i32, i32) -> !vrc.dispatch_desc
    %sin_event = vrc.dispatch %sin_desc(%sin, %positions, %sin_out) {
      argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32"],
      resource_accesses = ["read", "read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 32, 1, 1>,
      kernel_id = 242 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }
}

// -----

// The TinyLlama embedding (32000 rows of 2048 words) and a smaller table
// share the bounds of the embedding.

// CHECK-LABEL: module attributes
// CHECK-SAME: vrc.unity_device_kernels = [{argument_bounds = [{index = 3 : i64, max = 16384 : i64, min = 1 : i64}, {index = 4 : i64, max = 2048 : i64, min = 1 : i64}, {index = 5 : i64, max = 32000 : i64, min = 1 : i64}, {index = 6 : i64, max = 2 : i64, min = 1 : i64}], argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32"], buffer_word_limits = [{buffer_arg = 1 : i64, ceil_divisor = 4 : i64, factors = [3], scale_factors = [6]}, {buffer_arg = 2 : i64, factors = [3]}], global_offset = [0, 0, 0], global_size = [2048, 1, 1], input_words = [65536000, 32768], kernel = "udononnx_gather_axis0_f32", kernel_id = 242 : i64, local_size = [1, 1, 1], profile = "gather-f32", schema_version = 1 : i64, words = 2048 : i64}]
module {
  func.func @embed(%table: !vrc.buffer, %small: !vrc.buffer, %tokens: !vrc.buffer, %hidden: !vrc.buffer, %rows: !vrc.buffer) {
    %words = arith.constant 2048 : i32
    %axis = arith.constant 32000 : i32
    %small_inner = arith.constant 32 : i32
    %small_axis = arith.constant 2048 : i32
    %index_words = arith.constant 2 : i32
    %embed_desc = vrc.dispatch_desc_create %words, %words, %axis, %index_words {
      kernel_id = 242 : i32, scalar_kinds = ["i32", "i32", "i32", "i32"]
    } : (i32, i32, i32, i32) -> !vrc.dispatch_desc
    %embed = vrc.dispatch %embed_desc(%table, %tokens, %hidden) {
      argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32"],
      resource_accesses = ["read", "read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 2048, 1, 1>,
      kernel_id = 242 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %small_desc = vrc.dispatch_desc_create %words, %small_inner, %small_axis, %index_words {
      kernel_id = 242 : i32, scalar_kinds = ["i32", "i32", "i32", "i32"]
    } : (i32, i32, i32, i32) -> !vrc.dispatch_desc
    %small_event = vrc.dispatch %small_desc(%small, %tokens, %rows) {
      argument_kinds = ["buffer", "buffer", "buffer", "i32", "i32", "i32", "i32"],
      resource_accesses = ["read", "read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 2048, 1, 1>,
      kernel_id = 242 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }
}

// -----

// ATen normal_ reads a previous buffer for the words past numel and bounds
// numel and the thread count by one 16384-word row.

// CHECK-LABEL: module attributes
// CHECK-SAME: vrc.unity_device_kernels = [{argument_bounds = [{index = 2 : i64, max = 16384 : i64, min = 1 : i64}, {index = 3 : i64, max = 16384 : i64, min = 1 : i64}], argument_kinds = ["buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32"], global_offset = [0, 0, 0], global_size = [16384, 1, 1], input_words = [16384], kernel = "udonaten_normal", kernel_id = 254 : i64, local_size = [1, 1, 1], profile = "gather-f32", schema_version = 1 : i64, words = 16384 : i64}]
module {
  func.func @noise(%previous: !vrc.buffer, %latents: !vrc.buffer) {
    %numel = arith.constant 16384 : i32
    %zero = arith.constant 0 : i32
    %mean = arith.constant 0.0 : f32
    %std = arith.constant 1.0 : f32
    %desc = vrc.dispatch_desc_create %numel, %numel, %zero, %zero, %zero, %zero, %mean, %std {
      kernel_id = 254 : i32,
      scalar_kinds = ["i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32"]
    } : (i32, i32, i32, i32, i32, i32, f32, f32) -> !vrc.dispatch_desc
    %event = vrc.dispatch %desc(%previous, %latents) {
      argument_kinds = ["buffer", "buffer", "i32", "i32", "i32", "i32", "i32", "i32", "f32", "f32"],
      resource_accesses = ["read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 16384, 1, 1>,
      kernel_id = 254 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }
}
