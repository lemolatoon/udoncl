// RUN: %vrc-opt --vrc-raise-native-host-calls --verify-each %s > %t.raised
// RUN: %FileCheck %s < %t.raised
// RUN: %vrc-opt --vrc-lower-native-host-calls --verify-each %t.raised > %t.recovered
// RUN: %vrc-opt --verify-each %s > %t.original
// RUN: diff %t.recovered %t.original

// The library probes require the native Host adapter to retain the
// platform LLVM pointer-sized ABI when it raises and lowers a C call.
// CHECK: module attributes {vrc.native_host_calls}
// CHECK: func.func private @clSetKernelArg(!llvm.ptr, i32, i64, !llvm.ptr) -> i32
// CHECK: func.func @set_arg
// CHECK: [[HANDLE:%[^ ]+]] = llvm.load %arg0 : !llvm.ptr -> !llvm.ptr
// CHECK: udonhl.call @clSetKernelArg([[HANDLE]], %arg1, %arg2, %arg3)
// CHECK-SAME: call_policy = #udonhl<call_policy normal>
// CHECK-SAME: vrc.native_llvm_call

module {
  llvm.func @clSetKernelArg(!llvm.ptr, i32, i64, !llvm.ptr) -> i32
  llvm.func @set_arg(%kernel: !llvm.ptr, %index: i32, %size: i64, %value: !llvm.ptr) -> i32 {
    %loaded = llvm.load %kernel : !llvm.ptr -> !llvm.ptr
    %status = llvm.call @clSetKernelArg(%loaded, %index, %size, %value) : (!llvm.ptr, i32, i64, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
}
