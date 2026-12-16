// RUN: %vrc-opt --split-input-file --verify-diagnostics %s

module {
      func.func @bad(%execution: i32) {
        // expected-error@+1 {{layout version 1}}
        %frame = udonhl.frame_create %execution {layout_version = 2 : i32, slot_types = [i32]} : i32 -> !udonhl.frame
        return
      }
    }

// -----

module {
      func.func @bad(%execution: i32, %value: f32) {
        %frame = udonhl.frame_create %execution {layout_version = 1 : i32, slot_types = [i32]} : i32 -> !udonhl.frame
        // expected-error@+1 {{slot type does not match}}
        udonhl.frame_store %frame[0], %value {layout_version = 1 : i32, slot_types = [i32]} : f32
        return
      }
    }

// -----

module {
      func.func @bad(%execution: i32, %event: !vrc.event) attributes {vrc.async_effect = "may_suspend"} {
        %frame = udonhl.frame_create %execution {layout_version = 1 : i32, slot_types = [i32]} : i32 -> !udonhl.frame
        // expected-error@+1 {{not registered by resume_dispatch}}
        "udonhl.suspend"(%frame, %event) <{completion_slot = 0 : i32, reason = #udonhl<suspend_reason gpu>, resume_state = 7 : i32}> : (!udonhl.frame, !vrc.event) -> ()
      }
    }

// -----

module {
      func.func @bad(%execution: i32, %state: i32) attributes {vrc.async_effect = "may_suspend"} {
        %frame = udonhl.frame_create %execution {layout_version = 1 : i32, slot_types = [i32]} : i32 -> !udonhl.frame
        "udonhl.resume_dispatch"(%frame, %state)[^bb1, ^bb2] <{registered_states = array<i32: 0, 1>}> : (!udonhl.frame, i32) -> ()
      ^bb1:
        // expected-error@+1 {{gpu suspension requires a !vrc.event token}}
        "udonhl.suspend"(%frame) <{completion_slot = 0 : i32, reason = #udonhl<suspend_reason gpu>, resume_state = 1 : i32}> : (!udonhl.frame) -> ()
      ^bb2:
        return
      }
    }

// -----

module {
      "udonhl.global"() <{sym_name = "data", storage_type = i32, initial_value = 0 : i32, linkage = "internal", address_space = 1 : i32, alignment = 4 : i64}> : () -> ()
      func.func @bad() {
        // expected-error@+1 {{address space must match}}
        %pointer = udonhl.address_of @data : !udonhl.ptr<0>
        return
      }
    }

// -----

module {
      func.func @bad(%size: i32) {
        // expected-error@+1 {{positive power of two}}
        %pointer = "udonhl.alloca"(%size) <{alignment = 3 : i64}> : (i32) -> !udonhl.ptr<0>
        return
      }
    }

// -----

module {
      func.func @bad(%dst: !udonhl.ptr<0>, %src: !udonhl.ptr<1>, %size: i32) {
        // expected-error@+1 {{address spaces must match}}
        "udonhl.memcpy"(%dst, %src, %size) : (!udonhl.ptr<0>, !udonhl.ptr<1>, i32) -> ()
        return
      }
    }

// -----

module {
      func.func @bad(%pointer: !udonhl.ptr<0>) {
        // expected-error@+1 {{fixed-width scalar or vector}}
        %value = "udonhl.load"(%pointer) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> tensor<4xi32>
        return
      }
    }

// -----

module {
      func.func @bad(%array: tensor<4xf32>) {
        // expected-error@+1 {{cannot declare raw backing}}
        %view = "udonhl.array_view"(%array) <{element_byte_size = 4 : i32, memory_kind = #udonhl<memory_kind raw>}> : (tensor<4xf32>) -> !udonhl.ptr<0>
        return
      }
    }
