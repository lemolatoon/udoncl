// RUN: %vrc-opt --vrc-resolve-static-transfer-bindings %s > %t
// RUN: %vrc-opt --vrc-resolve-static-transfer-bindings %s > %t.repeat
// RUN: diff %t %t.repeat
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %FileCheck %s --check-prefix=COUNT1 < %t

// CHECK-DAG: candidate_count = 6 : i32
// CHECK-DAG: resolved_count = 5 : i32
// CHECK-DAG: unresolved_count = 1 : i32
// CHECK-DAG: requires_context_specialization_count = 1 : i32
// CHECK-DAG: transfer_kind = "write"
// CHECK-DAG: transfer_kind = "read"
// CHECK-DAG: transfer_kind = "copy"
// CHECK-DAG: access = "read", operand_index = 1 : i32
// CHECK-DAG: access = "write", operand_index = 2 : i32
// CHECK-DAG: resource_id = 9 : i32
// CHECK-DAG: resource_id = 2 : i32
// CHECK-DAG: requires_context_specialization = true
// COUNT1-COUNT-5: vrc.static_transfer_binding_snapshot
// COUNT1-NOT: vrc.static_transfer_binding_snapshot

module attributes {
  vrc.static_device_resource_discovery = {contexts = [{context_id = 9 : i32}, {context_id = 2 : i32}], schema_version = 1 : i32},
  vrc.static_device_resource_provenance = {discovery_schema_version = 1 : i32, schema_version = 1 : i32}
} {
  func.func private @clEnqueueWriteBuffer(i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32
  func.func private @clEnqueueReadBuffer(i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32
  func.func private @clEnqueueCopyBuffer(i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32

  func.func @run(%q: i32, %a: i32, %b: i32, %dynamic: i32) {
    %c0 = arith.constant 0 : i32
    %write = func.call @clEnqueueWriteBuffer(%q, %a, %c0, %c0, %c0, %c0, %c0, %c0, %c0) {vrc.static_device_operand_provenance = [{cases = [{call_path = [{callee = @helper, caller = @root_a, occurrence = 0 : i32}], may_be_null = false, resource_ids = [9 : i32], root = @root_a, unknown = false}, {call_path = [{callee = @helper, caller = @root_b, occurrence = 0 : i32}], may_be_null = false, resource_ids = [9 : i32], root = @root_b, unknown = false}], index = 1 : i32}]} : (i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32
    %read = func.call @clEnqueueReadBuffer(%q, %b, %c0, %c0, %c0, %c0, %c0, %c0, %c0) {vrc.static_device_operand_provenance = [{cases = [{call_path = [], may_be_null = false, resource_ids = [2 : i32], root = @run, unknown = false}], index = 1 : i32}]} : (i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32
    %copy = func.call @clEnqueueCopyBuffer(%q, %a, %b, %c0, %c0, %c0, %c0, %c0, %c0) {vrc.static_device_operand_provenance = [{cases = [{call_path = [], may_be_null = false, resource_ids = [9 : i32], root = @run, unknown = false}], index = 1 : i32}, {cases = [{call_path = [], may_be_null = false, resource_ids = [2 : i32], root = @run, unknown = false}], index = 2 : i32}]} : (i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32
    %specialized = func.call @clEnqueueWriteBuffer(%q, %a, %c0, %c0, %c0, %c0, %c0, %c0, %c0) {vrc.static_device_operand_provenance = [{cases = [{call_path = [{callee = @shared, caller = @root_a, occurrence = 0 : i32}], may_be_null = false, resource_ids = [9 : i32], root = @root_a, unknown = false}, {call_path = [{callee = @shared, caller = @root_b, occurrence = 1 : i32}], may_be_null = false, resource_ids = [2 : i32], root = @root_b, unknown = false}], index = 1 : i32}]} : (i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32
    %nullable = func.call @clEnqueueReadBuffer(%q, %dynamic, %c0, %c0, %c0, %c0, %c0, %c0, %c0) {vrc.static_device_operand_provenance = [{cases = [{call_path = [], may_be_null = true, resource_ids = [9 : i32], root = @run, unknown = false}], index = 1 : i32}]} : (i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32
    %not_allocation = func.call @clEnqueueWriteBuffer(%q, %dynamic, %c0, %c0, %c0, %c0, %c0, %c0, %c0) {vrc.static_device_operand_provenance = [{cases = [{call_path = [], may_be_null = false, resource_ids = [77 : i32], root = @run, unknown = false}], index = 1 : i32}]} : (i32, i32, i32, i32, i32, i32, i32, i32, i32) -> i32
    return
  }
}
