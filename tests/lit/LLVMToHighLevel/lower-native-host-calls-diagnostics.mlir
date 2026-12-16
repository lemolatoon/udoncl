// RUN: %vrc-opt --vrc-lower-native-host-calls --split-input-file --verify-diagnostics %s

// expected-error@+1 {{requires native Host call recovery}}
module {}

// -----

module attributes {vrc.native_host_calls} {
  func.func private @callee() attributes {vrc.native_llvm_function = {}}
  func.func @unsupported() attributes {vrc.native_llvm_function = {}} {
    // expected-error@+1 {{native call must retain its normal policy and original LLVM ABI}}
    udonhl.call @callee() {call_policy = #udonhl<call_policy recursive>, vrc.native_llvm_call = {}} : () -> ()
    return
  }
}
