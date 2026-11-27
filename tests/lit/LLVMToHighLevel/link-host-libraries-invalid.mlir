// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-link-host-libraries %s

// A library definition of a function the Host declares with another type.
module {
  // expected-error @+1 {{Host library definition has a mismatched ABI for clFinish: expected '(i32) -> i32', recovered '(i32, i32) -> i32'}}
  func.func private @clFinish(i32) -> i32
  module attributes {udoncl.host_library} {
    func.func @clFinish(%queue: i32, %flags: i32) -> i32 {
      return %queue : i32
    }
  }
}
