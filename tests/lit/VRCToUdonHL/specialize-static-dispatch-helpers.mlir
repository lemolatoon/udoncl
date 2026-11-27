// RUN: %vrc-opt --split-input-file --vrc-specialize-static-dispatch-functions --vrc-resolve-static-kernel-bindings %s | %FileCheck %s
// XFAIL: *

// A Host helper takes the input buffer of a launch as a parameter, and run()
// calls it with two allocations. The launch inside the helper calls the
// enqueue entry point with a buffer whose provenance has one case per call
// site of the helper. The helper is cloned for its second call site, the
// provenance inside each copy keeps the cases of its own call site, and the
// entry point is then cloned per buffer, so each launch binds its own buffer.

// CHECK: vrc.static_kernel_bindings = {candidate_count = 2 : i32, schema_version = 1 : i32, snapshot_count = 2 : i32, unresolved_count = 0 : i32}
// CHECK-LABEL: func.func @run
// CHECK: call @helper(%{{.*}}, %{{.*}})
// CHECK: call @helper.__udoncl_dispatch_site_1(%{{.*}}, %{{.*}})
// CHECK-LABEL: func.func private @helper(
// CHECK: call @enqueue(
// CHECK-SAME: vrc.static_device_operand_provenance = [{cases = [{call_path = [{callee = @helper, caller = @run, occurrence = 0 : i32}], may_be_null = true, resource_ids = [1 : i32], root = @run, unknown = false}], index = 0 : i32}
// CHECK-LABEL: func.func private @helper.__udoncl_dispatch_site_1(
// CHECK: call @enqueue.__udoncl_dispatch_site_1(
// CHECK-SAME: vrc.static_device_operand_provenance = [{cases = [{call_path = [{callee = @helper, caller = @run, occurrence = 1 : i32}], may_be_null = true, resource_ids = [2 : i32], root = @run, unknown = false}], index = 0 : i32}
// CHECK-LABEL: func.func private @enqueue(
// CHECK: = vrc.dispatch %
// CHECK-SAME: vrc.static_kernel_binding_snapshot = {kernel_id = 1024 : i32, resources = [{access = "read", kind = "allocation", operand_index = 0 : i32, resource_id = 1 : i32}, {access = "write", kind = "allocation", operand_index = 1 : i32, resource_id = 3 : i32}]
// CHECK-LABEL: func.func private @enqueue.__udoncl_dispatch_site_1(
// CHECK: = vrc.dispatch %
// CHECK-SAME: vrc.static_kernel_binding_snapshot = {kernel_id = 1024 : i32, resources = [{access = "read", kind = "allocation", operand_index = 0 : i32, resource_id = 2 : i32}, {access = "write", kind = "allocation", operand_index = 1 : i32, resource_id = 3 : i32}]
module attributes {
  vrc.static_device_resource_provenance = {
    discovery_schema_version = 1 : i32,
    schema_version = 1 : i32
  }
} {
  func.func private @udoncl_mem_physical_token(!udonhl.ptr<0>) -> i32

  func.func @run(%a: !udonhl.ptr<0>, %b: !udonhl.ptr<0>, %factor: f32) {
    %0 = call @helper(%a, %factor) {
      vrc.static_device_call_site = {callee = @helper, occurrence = 0 : i32},
      vrc.static_device_operand_provenance = [
        {cases = [{call_path = [], may_be_null = true, resource_ids = [1 : i32], root = @run, unknown = false}], index = 0 : i32}]
    } : (!udonhl.ptr<0>, f32) -> i32
    %1 = call @helper(%b, %factor) {
      vrc.static_device_call_site = {callee = @helper, occurrence = 1 : i32},
      vrc.static_device_operand_provenance = [
        {cases = [{call_path = [], may_be_null = true, resource_ids = [2 : i32], root = @run, unknown = false}], index = 0 : i32}]
    } : (!udonhl.ptr<0>, f32) -> i32
    return
  }

  func.func private @helper(%input: !udonhl.ptr<0>, %factor: f32) -> i32 {
    %c4 = arith.constant 4 : i32
    %cell = "udonhl.alloca"(%c4) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%input, %cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %loaded = "udonhl.load"(%cell) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>
    %out = "udonhl.inttoptr"(%c4) : (i32) -> !udonhl.ptr<0>
    %status = call @enqueue(%loaded, %out, %factor) {
      vrc.static_device_operand_provenance = [
        {cases = [
          {call_path = [{callee = @helper, caller = @run, occurrence = 0 : i32}], may_be_null = true, resource_ids = [1 : i32], root = @run, unknown = false},
          {call_path = [{callee = @helper, caller = @run, occurrence = 1 : i32}], may_be_null = true, resource_ids = [2 : i32], root = @run, unknown = false}], index = 0 : i32},
        {cases = [
          {call_path = [{callee = @helper, caller = @run, occurrence = 0 : i32}], may_be_null = true, resource_ids = [3 : i32], root = @run, unknown = false},
          {call_path = [{callee = @helper, caller = @run, occurrence = 1 : i32}], may_be_null = true, resource_ids = [3 : i32], root = @run, unknown = false}], index = 1 : i32}]
    } : (!udonhl.ptr<0>, !udonhl.ptr<0>, f32) -> i32
    return %status : i32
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

// Two helpers deep: run() calls @outer with two allocations, and @outer passes
// its buffer on to @inner from one call site. The provenance inside @inner
// tells the two buffers apart only by the call site of @outer, so @outer is
// cloned first, then @inner for the call inside each copy of @outer.

// CHECK: vrc.static_kernel_bindings = {candidate_count = 2 : i32, schema_version = 1 : i32, snapshot_count = 2 : i32, unresolved_count = 0 : i32}
// CHECK-LABEL: func.func @run
// CHECK: call @outer(
// CHECK: call @outer.__udoncl_dispatch_site_1(
// CHECK-LABEL: func.func private @outer(
// CHECK: call @inner(
// CHECK-SAME: resource_ids = [1 : i32], root = @run, unknown = false}], index = 0 : i32}
// CHECK-LABEL: func.func private @outer.__udoncl_dispatch_site_1(
// CHECK: call @inner.__udoncl_dispatch_site_1(
// CHECK-SAME: resource_ids = [2 : i32], root = @run, unknown = false}], index = 0 : i32}
// CHECK-LABEL: func.func private @inner(
// CHECK: call @enqueue(
// CHECK-SAME: resource_ids = [1 : i32], root = @run, unknown = false}], index = 0 : i32}
// CHECK-LABEL: func.func private @inner.__udoncl_dispatch_site_1(
// CHECK: call @enqueue.__udoncl_dispatch_site_1(
// CHECK-SAME: resource_ids = [2 : i32], root = @run, unknown = false}], index = 0 : i32}
// CHECK-LABEL: func.func private @enqueue(
// CHECK: = vrc.dispatch %
// CHECK-SAME: resource_id = 1 : i32}, {access = "write"
// CHECK-LABEL: func.func private @enqueue.__udoncl_dispatch_site_1(
// CHECK: = vrc.dispatch %
// CHECK-SAME: resource_id = 2 : i32}, {access = "write"
module attributes {
  vrc.static_device_resource_provenance = {
    discovery_schema_version = 1 : i32,
    schema_version = 1 : i32
  }
} {
  func.func private @udoncl_mem_physical_token(!udonhl.ptr<0>) -> i32

  func.func @run(%a: !udonhl.ptr<0>, %b: !udonhl.ptr<0>, %factor: f32) {
    %0 = call @outer(%a, %factor) {
      vrc.static_device_call_site = {callee = @outer, occurrence = 0 : i32},
      vrc.static_device_operand_provenance = [
        {cases = [{call_path = [], may_be_null = true, resource_ids = [1 : i32], root = @run, unknown = false}], index = 0 : i32}]
    } : (!udonhl.ptr<0>, f32) -> i32
    %1 = call @outer(%b, %factor) {
      vrc.static_device_call_site = {callee = @outer, occurrence = 1 : i32},
      vrc.static_device_operand_provenance = [
        {cases = [{call_path = [], may_be_null = true, resource_ids = [2 : i32], root = @run, unknown = false}], index = 0 : i32}]
    } : (!udonhl.ptr<0>, f32) -> i32
    return
  }

  func.func private @outer(%input: !udonhl.ptr<0>, %factor: f32) -> i32 {
    %status = call @inner(%input, %factor) {
      vrc.static_device_call_site = {callee = @inner, occurrence = 0 : i32},
      vrc.static_device_operand_provenance = [
        {cases = [
          {call_path = [{callee = @outer, caller = @run, occurrence = 0 : i32}], may_be_null = true, resource_ids = [1 : i32], root = @run, unknown = false},
          {call_path = [{callee = @outer, caller = @run, occurrence = 1 : i32}], may_be_null = true, resource_ids = [2 : i32], root = @run, unknown = false}], index = 0 : i32}]
    } : (!udonhl.ptr<0>, f32) -> i32
    return %status : i32
  }

  func.func private @inner(%input: !udonhl.ptr<0>, %factor: f32) -> i32 {
    %c4 = arith.constant 4 : i32
    %out = "udonhl.inttoptr"(%c4) : (i32) -> !udonhl.ptr<0>
    %status = call @enqueue(%input, %out, %factor) {
      vrc.static_device_operand_provenance = [
        {cases = [
          {call_path = [{callee = @outer, caller = @run, occurrence = 0 : i32}, {callee = @inner, caller = @outer, occurrence = 0 : i32}], may_be_null = true, resource_ids = [1 : i32], root = @run, unknown = false},
          {call_path = [{callee = @outer, caller = @run, occurrence = 1 : i32}, {callee = @inner, caller = @outer, occurrence = 0 : i32}], may_be_null = true, resource_ids = [2 : i32], root = @run, unknown = false}], index = 0 : i32},
        {cases = [
          {call_path = [{callee = @outer, caller = @run, occurrence = 0 : i32}, {callee = @inner, caller = @outer, occurrence = 0 : i32}], may_be_null = true, resource_ids = [3 : i32], root = @run, unknown = false},
          {call_path = [{callee = @outer, caller = @run, occurrence = 1 : i32}, {callee = @inner, caller = @outer, occurrence = 0 : i32}], may_be_null = true, resource_ids = [3 : i32], root = @run, unknown = false}], index = 1 : i32}]
    } : (!udonhl.ptr<0>, !udonhl.ptr<0>, f32) -> i32
    return %status : i32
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
