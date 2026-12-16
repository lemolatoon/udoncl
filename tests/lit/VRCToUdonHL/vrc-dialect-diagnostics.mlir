// RUN: %vrc-opt --split-input-file --verify-diagnostics %s

module {
  func.func @bad(%desc: !vrc.dispatch_desc, %input: !vrc.buffer, %output: !vrc.buffer, %index: i32) {
    // expected-error@+1 {{positions and index operands must appear together}}
    %event = vrc.dispatch %desc(%input, %output) static_indices(%index) {argument_kinds = ["buffer", "buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 9 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["read", "write"]} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, i32) -> !vrc.event
    return
  }
}

// -----

module {
  func.func @bad(%desc: !vrc.dispatch_desc, %input: !vrc.buffer, %output: !vrc.buffer, %index: i32) {
    // expected-error@+1 {{positions and index operands must appear together}}
    %event = vrc.dispatch %desc(%input, %output) {argument_kinds = ["buffer", "buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 9 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["read", "write"], static_resource_positions = array<i32: 0>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer) -> !vrc.event
    return
  }
}

// -----

module {
  func.func @bad(%desc: !vrc.dispatch_desc, %input: !vrc.buffer, %output: !vrc.buffer, %index: i32) {
    // expected-error@+1 {{position count must match index operands}}
    %event = vrc.dispatch %desc(%input, %output) static_indices(%index) {argument_kinds = ["buffer", "buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 9 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["read", "write"], static_resource_positions = array<i32: 0, 1>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, i32) -> !vrc.event
    return
  }
}

// -----

module {
  func.func @bad(%desc: !vrc.dispatch_desc, %input: !vrc.buffer, %output: !vrc.buffer, %index: i32) {
    // expected-error@+1 {{positions must be sorted and unique}}
    %event = vrc.dispatch %desc(%input, %output) static_indices(%index, %index) {argument_kinds = ["buffer", "buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 9 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["read", "write"], static_resource_positions = array<i32: 0, 0>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, i32, i32) -> !vrc.event
    return
  }
}

// -----

module {
  func.func @bad(%desc: !vrc.dispatch_desc, %input: !vrc.buffer, %output: !vrc.buffer, %index: i32) {
    // expected-error@+1 {{positions must be sorted and unique}}
    %event = vrc.dispatch %desc(%input, %output) static_indices(%index, %index) {argument_kinds = ["buffer", "buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 9 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["read", "write"], static_resource_positions = array<i32: 1, 0>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, i32, i32) -> !vrc.event
    return
  }
}

// -----

module {
  func.func @bad(%desc: !vrc.dispatch_desc, %input: !vrc.buffer, %output: !vrc.buffer, %index: i32) {
    // expected-error@+1 {{position is out of range}}
    %event = vrc.dispatch %desc(%input, %output) static_indices(%index) {argument_kinds = ["buffer", "buffer"], global_offset = array<i32: 0, 0, 0>, global_size = array<i32: 1, 1, 1>, kernel_id = 9 : i32, local_size = array<i32: 1, 1, 1>, resource_accesses = ["read", "write"], static_resource_positions = array<i32: 2>} : (!vrc.dispatch_desc, !vrc.buffer, !vrc.buffer, i32) -> !vrc.event
    return
  }
}

// -----

module {
  func.func @bad(%event: !vrc.event) -> i32 {
    // expected-error@+1 {{requires a may_suspend Host function}}
    %status = vrc.await %event : (!vrc.event) -> i32
    return %status : i32
  }
}

// -----

module {
  func.func @bad(%buffer: !vrc.buffer) -> !vrc.event {
    %zero = arith.constant 0 : i32
    %bytes = arith.constant 16 : i32
    // expected-error@+1 {{constant Host pointer must be non-null}}
    %event = vrc.buffer_upload %buffer, %zero, %bytes, %zero : (!vrc.buffer, i32, i32, i32) -> !vrc.event
    return %event : !vrc.event
  }
}

// -----

module {
  // expected-error@+1 {{unknown}}
  vrc.made_up
}

// -----

module {
  // expected-error@+1 {{unknown}}
  udonhl.made_up
}

// -----

module {
  // expected-error@+1 {{unknown}}
  vrcgpu.made_up
}
