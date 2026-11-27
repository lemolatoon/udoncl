// RUN: %vrc-opt --vrc-link-host-libraries %s | %FileCheck %s

// A recovered Host library that udonclc nests in the Host, marked
// `udoncl.host_library`, is merged into it: its definition of a function
// the Host declares replaces the declaration, its declaration of a function
// the Host defines is dropped, its other symbols and the module attributes
// the Host does not have are appended, and the library module is gone.

// CHECK: module attributes {udoncl.host = "host", udoncl.runtime = "runtime"} {
// CHECK-NOT: module
// CHECK-NOT: func.func private @clCreateKernel
// CHECK-LABEL: func.func @initialize() -> i32
// CHECK: call @clCreateKernel(%{{.*}}) : (i32) -> i32
// CHECK-LABEL: func.func @host_helper(
// CHECK-NOT: func.func private @host_helper
// CHECK-LABEL: func.func @clCreateKernel(
// CHECK: call @host_helper(%{{.*}}) : (i32) -> i32
// CHECK: call @runtime_only(%{{.*}}) : (i32) -> i32
// CHECK-LABEL: func.func private @runtime_only(
// CHECK-NOT: udoncl.host_library
module attributes {udoncl.host = "host"} {
  func.func private @clCreateKernel(i32) -> i32
  func.func @initialize() -> i32 {
    %one = arith.constant 1 : i32
    %kernel = call @clCreateKernel(%one) : (i32) -> i32
    return %kernel : i32
  }
  func.func @host_helper(%value: i32) -> i32 {
    return %value : i32
  }
  module attributes {udoncl.host_library, udoncl.host = "library",
                     udoncl.runtime = "runtime"} {
    func.func private @host_helper(i32) -> i32
    func.func @clCreateKernel(%value: i32) -> i32 {
      %helped = call @host_helper(%value) : (i32) -> i32
      %result = call @runtime_only(%helped) : (i32) -> i32
      return %result : i32
    }
    func.func private @runtime_only(%value: i32) -> i32 {
      return %value : i32
    }
  }
}
