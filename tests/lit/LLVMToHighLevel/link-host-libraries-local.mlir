// RUN: %vrc-opt --split-input-file --vrc-link-host-libraries %s | %FileCheck %s
// XFAIL: *

// Only symbols of external linkage resolve by name. clang names the string
// literals of every module @.str, @.str.1, ..., so a Host and the OpenCL
// runtime have private globals of the same names: both survive linking
// under distinct names, and each function still reads its own.

// CHECK-DAG: "udonhl.global"() <{{.*}}initial_value = array<i8: 107, 95, 97, 0>{{.*}}sym_name = ".str"}>
// CHECK-DAG: "udonhl.global"() <{{.*}}initial_value = array<i8: 107, 95, 99, 0>{{.*}}sym_name = "[[LIBRARY_STR:[^"]+]]"}>
// CHECK-LABEL: func.func @host_name()
// CHECK: udonhl.address_of @".str" :
// CHECK-LABEL: func.func @library_name()
// CHECK: udonhl.address_of @"[[LIBRARY_STR]]" :
module {
  "udonhl.global"() <{alignment = 1 : i64, constant, initial_value = array<i8: 107, 95, 97, 0>, linkage = "internal", storage_type = !llvm.array<4 x i8>, sym_name = ".str"}> : () -> ()
  func.func @host_name() -> !udonhl.ptr<0> {
    %name = udonhl.address_of @".str" : !udonhl.ptr<0>
    return %name : !udonhl.ptr<0>
  }
  module attributes {udoncl.host_library} {
    "udonhl.global"() <{alignment = 1 : i64, constant, initial_value = array<i8: 107, 95, 99, 0>, linkage = "internal", storage_type = !llvm.array<4 x i8>, sym_name = ".str"}> : () -> ()
    func.func @library_name() -> !udonhl.ptr<0> {
      %name = udonhl.address_of @".str" : !udonhl.ptr<0>
      return %name : !udonhl.ptr<0>
    }
  }
}

// -----

// Static functions of the same name: each module calls its own.

// CHECK-LABEL: func.func private @helper(
// CHECK-NEXT: arith.constant 1 : i32
// CHECK-LABEL: func.func @host_entry(
// CHECK: call @helper(
// CHECK-LABEL: func.func @library_entry(
// CHECK: call @[[LIBRARY_HELPER:[^(]+]](
// CHECK: func.func private @[[LIBRARY_HELPER]](
// CHECK-NEXT: arith.constant 2 : i32
module {
  func.func private @helper(%value: i32) -> i32 {
    %one = arith.constant 1 : i32
    %result = arith.addi %value, %one : i32
    return %result : i32
  }
  func.func @host_entry(%value: i32) -> i32 {
    %result = call @helper(%value) : (i32) -> i32
    return %result : i32
  }
  module attributes {udoncl.host_library} {
    func.func @library_entry(%value: i32) -> i32 {
      %result = call @helper(%value) : (i32) -> i32
      return %result : i32
    }
    func.func private @helper(%value: i32) -> i32 {
      %two = arith.constant 2 : i32
      %result = arith.addi %value, %two : i32
      return %result : i32
    }
  }
}

// -----

// Host locals named like a symbol of external linkage of the library, an
// external definition or a declaration: the library's keeps the name, which
// the library resolves against, and the Host's is renamed.

// CHECK: "udonhl.global"() <{{.*}}initial_value = 1 : i32, linkage = "internal"{{.*}}sym_name = "[[HOST_COUNTER:[^"]+]]"}>
// CHECK-LABEL: func.func @host_count()
// CHECK: udonhl.address_of @[[HOST_COUNTER]] :
// CHECK-LABEL: func.func @host_status()
// CHECK: call @[[HOST_STATUS:[^(]+]]()
// CHECK: call @[[HOST_LOG:[^(]+]]()
// CHECK: func.func private @[[HOST_STATUS]]()
// CHECK-NEXT: arith.constant 1 : i32
// CHECK: func.func private @[[HOST_LOG]]()
// CHECK-NEXT: arith.constant 3 : i32
// CHECK: "udonhl.global"() <{{.*}}initial_value = 2 : i32, linkage = "external"{{.*}}sym_name = "counter"}>
// CHECK-LABEL: func.func @library_count()
// CHECK: udonhl.address_of @counter :
// CHECK-LABEL: func.func @library_status()
// CHECK: call @status()
// CHECK: call @log()
// CHECK-LABEL: func.func @status()
// CHECK-NEXT: arith.constant 2 : i32
// CHECK: func.func private @log() -> i32{{$}}
module {
  "udonhl.global"() <{alignment = 4 : i64, initial_value = 1 : i32, linkage = "internal", storage_type = i32, sym_name = "counter"}> : () -> ()
  func.func @host_count() -> !udonhl.ptr<0> {
    %counter = udonhl.address_of @counter : !udonhl.ptr<0>
    return %counter : !udonhl.ptr<0>
  }
  func.func @host_status() -> i32 {
    %status = call @status() : () -> i32
    %logged = call @log() : () -> i32
    %result = arith.addi %status, %logged : i32
    return %result : i32
  }
  func.func private @status() -> i32 {
    %one = arith.constant 1 : i32
    return %one : i32
  }
  func.func private @log() -> i32 {
    %three = arith.constant 3 : i32
    return %three : i32
  }
  module attributes {udoncl.host_library} {
    "udonhl.global"() <{alignment = 4 : i64, initial_value = 2 : i32, linkage = "external", storage_type = i32, sym_name = "counter"}> : () -> ()
    func.func @library_count() -> !udonhl.ptr<0> {
      %counter = udonhl.address_of @counter : !udonhl.ptr<0>
      return %counter : !udonhl.ptr<0>
    }
    func.func @library_status() -> i32 {
      %status = call @status() : () -> i32
      %logged = call @log() : () -> i32
      %result = arith.addi %status, %logged : i32
      return %result : i32
    }
    func.func @status() -> i32 {
      %two = arith.constant 2 : i32
      return %two : i32
    }
    func.func private @log() -> i32
  }
}
