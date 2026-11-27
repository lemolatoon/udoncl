// RUN: %vrc-opt --split-input-file --vrc-specialize-static-dispatch-functions --vrc-resolve-static-kernel-bindings %s | %FileCheck %s
// XFAIL: *

// One kernel launched from two sites with different static buffers: the
// OpenCL runtime's enqueue entry point dispatches the buffers it is passed,
// and its two callers pass two allocations. The entry point is cloned for the
// second caller, so each dispatch site binds the buffers of its own caller.

// CHECK-LABEL: func.func @run
// CHECK: call @enqueue(%{{.*}}, %{{.*}}, %{{.*}})
// CHECK: call @enqueue.__udoncl_dispatch_site_1(%{{.*}}, %{{.*}}, %{{.*}})
// CHECK-LABEL: func.func private @enqueue(
// CHECK: vrc.dispatch
// CHECK-SAME: vrc.static_kernel_binding_snapshot = {kernel_id = 1024 : i32, resources = [{access = "read", kind = "allocation", operand_index = 0 : i32, resource_id = 1 : i32}, {access = "write", kind = "allocation", operand_index = 1 : i32, resource_id = 3 : i32}]
// CHECK-LABEL: func.func private @enqueue.__udoncl_dispatch_site_1(
// CHECK: vrc.dispatch
// CHECK-SAME: vrc.static_kernel_binding_snapshot = {kernel_id = 1024 : i32, resources = [{access = "read", kind = "allocation", operand_index = 0 : i32, resource_id = 2 : i32}, {access = "write", kind = "allocation", operand_index = 1 : i32, resource_id = 3 : i32}]
// CHECK: vrc.static_kernel_bindings = {candidate_count = 2 : i32, schema_version = 1 : i32, snapshot_count = 2 : i32, unresolved_count = 0 : i32}
module attributes {
  vrc.static_device_resource_provenance = {
    discovery_schema_version = 1 : i32,
    schema_version = 1 : i32
  }
} {
  func.func private @udoncl_mem_physical_token(!udonhl.ptr<0>) -> i32

  func.func @run(%a: !udonhl.ptr<0>, %b: !udonhl.ptr<0>, %out: !udonhl.ptr<0>, %factor: f32) {
    %0 = call @enqueue(%a, %out, %factor) {
      vrc.static_device_operand_provenance = [
        {cases = [{call_path = [], may_be_null = true, resource_ids = [1 : i32], root = @run, unknown = false}], index = 0 : i32},
        {cases = [{call_path = [], may_be_null = true, resource_ids = [3 : i32], root = @run, unknown = false}], index = 1 : i32}]
    } : (!udonhl.ptr<0>, !udonhl.ptr<0>, f32) -> i32
    %1 = call @enqueue(%b, %out, %factor) {
      vrc.static_device_operand_provenance = [
        {cases = [{call_path = [], may_be_null = true, resource_ids = [2 : i32], root = @run, unknown = false}], index = 0 : i32},
        {cases = [{call_path = [], may_be_null = true, resource_ids = [3 : i32], root = @run, unknown = false}], index = 1 : i32}]
    } : (!udonhl.ptr<0>, !udonhl.ptr<0>, f32) -> i32
    return
  }

  func.func private @enqueue(%input: !udonhl.ptr<0>, %output: !udonhl.ptr<0>, %factor: f32) -> i32 {
    %input_token = call @udoncl_mem_physical_token(%input) : (!udonhl.ptr<0>) -> i32
    %output_token = call @udoncl_mem_physical_token(%output) : (!udonhl.ptr<0>) -> i32
    %descriptor = vrc.dispatch_desc_create %factor {kernel_id = 1024 : i32, scalar_kinds = ["f32"]} : (f32) -> !vrc.dispatch_desc
    %read = builtin.unrealized_conversion_cast %input_token : i32 to !vrc.buffer
    %write = builtin.unrealized_conversion_cast %output_token : i32 to !vrc.buffer
    %event = vrc.dispatch %descriptor(%read, %write) {
      argument_kinds = ["buffer", "buffer", "f32"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 32, 1, 1>,
      kernel_id = 1024 : i32,
      local_size = array<i32: 1, 1, 1>,
      resource_accesses = ["read", "write"]
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %status = builtin.unrealized_conversion_cast %event : !vrc.event to i32
    return %status : i32
  }
}

// -----

// Both callers pass the same allocations: the entry point is not cloned.

// CHECK-LABEL: func.func @same
// CHECK: call @enqueue(
// CHECK: call @enqueue(
// CHECK-NOT: __udoncl_dispatch_site
// CHECK: vrc.static_kernel_bindings = {candidate_count = 1 : i32, schema_version = 1 : i32, snapshot_count = 1 : i32, unresolved_count = 0 : i32}
module attributes {
  vrc.static_device_resource_provenance = {
    discovery_schema_version = 1 : i32,
    schema_version = 1 : i32
  }
} {
  func.func private @udoncl_mem_physical_token(!udonhl.ptr<0>) -> i32

  func.func @same(%a: !udonhl.ptr<0>, %out: !udonhl.ptr<0>, %factor: f32) {
    %0 = call @enqueue(%a, %out, %factor) {
      vrc.static_device_operand_provenance = [
        {cases = [{call_path = [], may_be_null = true, resource_ids = [1 : i32], root = @same, unknown = false}], index = 0 : i32},
        {cases = [{call_path = [], may_be_null = true, resource_ids = [3 : i32], root = @same, unknown = false}], index = 1 : i32}]
    } : (!udonhl.ptr<0>, !udonhl.ptr<0>, f32) -> i32
    %1 = call @enqueue(%a, %out, %factor) {
      vrc.static_device_operand_provenance = [
        {cases = [{call_path = [], may_be_null = true, resource_ids = [1 : i32], root = @same, unknown = false}], index = 0 : i32},
        {cases = [{call_path = [], may_be_null = true, resource_ids = [3 : i32], root = @same, unknown = false}], index = 1 : i32}]
    } : (!udonhl.ptr<0>, !udonhl.ptr<0>, f32) -> i32
    return
  }

  func.func private @enqueue(%input: !udonhl.ptr<0>, %output: !udonhl.ptr<0>, %factor: f32) -> i32 {
    %input_token = call @udoncl_mem_physical_token(%input) : (!udonhl.ptr<0>) -> i32
    %output_token = call @udoncl_mem_physical_token(%output) : (!udonhl.ptr<0>) -> i32
    %descriptor = vrc.dispatch_desc_create %factor {kernel_id = 1024 : i32, scalar_kinds = ["f32"]} : (f32) -> !vrc.dispatch_desc
    %read = builtin.unrealized_conversion_cast %input_token : i32 to !vrc.buffer
    %write = builtin.unrealized_conversion_cast %output_token : i32 to !vrc.buffer
    %event = vrc.dispatch %descriptor(%read, %write) {
      argument_kinds = ["buffer", "buffer", "f32"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 32, 1, 1>,
      kernel_id = 1024 : i32,
      local_size = array<i32: 1, 1, 1>,
      resource_accesses = ["read", "write"]
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %status = builtin.unrealized_conversion_cast %event : !vrc.event to i32
    return %status : i32
  }
}

// -----

// A caller whose buffer is not one known allocation leaves the entry point
// alone; the binding resolution reports the dispatch as unresolved.

// CHECK-LABEL: func.func @unknown
// CHECK: call @enqueue(
// CHECK: call @enqueue(
// CHECK-NOT: __udoncl_dispatch_site
// CHECK: vrc.static_kernel_bindings = {candidate_count = 1 : i32, schema_version = 1 : i32, snapshot_count = 0 : i32, unresolved_count = 1 : i32}
module attributes {
  vrc.static_device_resource_provenance = {
    discovery_schema_version = 1 : i32,
    schema_version = 1 : i32
  }
} {
  func.func private @udoncl_mem_physical_token(!udonhl.ptr<0>) -> i32

  func.func @unknown(%a: !udonhl.ptr<0>, %b: !udonhl.ptr<0>, %out: !udonhl.ptr<0>, %factor: f32) {
    %0 = call @enqueue(%a, %out, %factor) {
      vrc.static_device_operand_provenance = [
        {cases = [{call_path = [], may_be_null = true, resource_ids = [1 : i32], root = @unknown, unknown = false}], index = 0 : i32},
        {cases = [{call_path = [], may_be_null = true, resource_ids = [3 : i32], root = @unknown, unknown = false}], index = 1 : i32}]
    } : (!udonhl.ptr<0>, !udonhl.ptr<0>, f32) -> i32
    %1 = call @enqueue(%b, %out, %factor) {
      vrc.static_device_operand_provenance = [
        {cases = [{call_path = [], may_be_null = true, resource_ids = [1 : i32, 2 : i32], root = @unknown, unknown = false}], index = 0 : i32},
        {cases = [{call_path = [], may_be_null = true, resource_ids = [3 : i32], root = @unknown, unknown = false}], index = 1 : i32}]
    } : (!udonhl.ptr<0>, !udonhl.ptr<0>, f32) -> i32
    return
  }

  func.func private @enqueue(%input: !udonhl.ptr<0>, %output: !udonhl.ptr<0>, %factor: f32) -> i32 {
    %input_token = call @udoncl_mem_physical_token(%input) : (!udonhl.ptr<0>) -> i32
    %output_token = call @udoncl_mem_physical_token(%output) : (!udonhl.ptr<0>) -> i32
    %descriptor = vrc.dispatch_desc_create %factor {kernel_id = 1024 : i32, scalar_kinds = ["f32"]} : (f32) -> !vrc.dispatch_desc
    %read = builtin.unrealized_conversion_cast %input_token : i32 to !vrc.buffer
    %write = builtin.unrealized_conversion_cast %output_token : i32 to !vrc.buffer
    %event = vrc.dispatch %descriptor(%read, %write) {
      argument_kinds = ["buffer", "buffer", "f32"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 32, 1, 1>,
      kernel_id = 1024 : i32,
      local_size = array<i32: 1, 1, 1>,
      resource_accesses = ["read", "write"]
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    %status = builtin.unrealized_conversion_cast %event : !vrc.event to i32
    return %status : i32
  }
}
