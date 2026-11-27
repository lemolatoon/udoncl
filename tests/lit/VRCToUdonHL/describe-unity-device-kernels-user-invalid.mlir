// RUN: %vrc-opt --verify-diagnostics --vrc-describe-unity-device-kernels="user-kernel-ids=600 user-kernel-names=fill" %s

// A user kernel writes one word per work item to its output: the 2 x 1
// NDRange writes 8 bytes, which the 4-byte buffer the launch passes cannot
// hold.
module attributes {
  vrc.static_device_resource_requirements = {resources = [
    {capacity_bytes = 128 : i64, format = "rgba8_unorm", memory_flags = 4 : i64, resource_id = 0 : i32, resource_kind = "allocation", usage = "storage"},
    {capacity_bytes = 4 : i64, format = "rgba8_unorm", memory_flags = 2 : i64, resource_id = 1 : i32, resource_kind = "allocation", usage = "storage"}
  ], schema_version = 1 : i32}
} {
  func.func private @__vrc_enqueue_user_600_2_fill(!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
  func.func @run(%queue: !udonhl.ptr<0>, %input: !udonhl.ptr<0>, %output: !udonhl.ptr<0>, %x: !vrc.buffer, %y: !vrc.buffer) -> i32 {
    // expected-error @below {{OpenCL kernel fill (id 600) writes 8 bytes to output argument 1, one 4-byte word per work item of its NDRange, but a launch passes a cl_mem of 4 bytes; create that buffer with at least 8 bytes or launch at most 1 work items}}
    %status = func.call @__vrc_enqueue_user_600_2_fill(%queue, %input, %output) {vrc.static_device_operand_provenance = [{cases = [{call_path = [], may_be_null = true, resource_ids = [0 : i32], root = @run, unknown = false}], index = 1 : i32}, {cases = [{call_path = [], may_be_null = true, resource_ids = [1 : i32], root = @run, unknown = false}], index = 2 : i32}]} : (!udonhl.ptr<0>, !udonhl.ptr<0>, !udonhl.ptr<0>) -> i32
    %desc = vrc.dispatch_desc_create {
      kernel_id = 600 : i32, scalar_kinds = []
    } : () -> !vrc.dispatch_desc
    %event = vrc.dispatch %desc(%x, %y) {
      argument_kinds = ["buffer", "buffer"],
      resource_accesses = ["read", "write"],
      global_offset = array<i32: 0, 0, 0>,
      global_size = array<i32: 2, 1, 1>,
      kernel_id = 600 : i32,
      local_size = array<i32: 1, 1, 1>
    } : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return %status : i32
  }
}
