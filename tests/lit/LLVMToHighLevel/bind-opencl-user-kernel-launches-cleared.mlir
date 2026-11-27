// RUN: %vrc-opt --vrc-bind-opencl-user-kernel-launches %s | %FileCheck %s
// XFAIL: *

// A kernel handle that dispose clears to 0 still holds one kernel: 0 is no
// kernel. Its launch is bound, and since the handle may be 0 the bound call
// runs only for a handle that is not; for 0 the launch returns
// CL_INVALID_KERNEL, as clEnqueueNDRangeKernel does. The global work size is
// recorded as for any launch.

// CHECK: udoncl.opencl_user_launch_sizes = {global_sizes = {fill = array<i64: 32, 1, 1>}, unresolved = {}}
// CHECK-LABEL: llvm.func @run
// CHECK: %[[KERNEL:.*]] = llvm.load %{{.*}} {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[CLEARED:.*]] = llvm.icmp "eq" %[[KERNEL]], %[[NULL]] : !llvm.ptr
// CHECK-NEXT: llvm.cond_br %[[CLEARED]], ^[[INVALID:.*]], ^[[LAUNCH:[^ ]*]]
// CHECK: ^[[LAUNCH]]:
// CHECK-NEXT: %[[BOUND:.*]] = llvm.call @__vrc_enqueue_user_1024_1_fill(
// CHECK-NEXT: llvm.br ^[[JOIN:.*]](%[[BOUND]] : i32)
// CHECK: ^[[INVALID]]:
// CHECK-NEXT: %[[INVALID_KERNEL:.*]] = llvm.mlir.constant(-48 : i32) : i32
// CHECK-NEXT: llvm.br ^[[JOIN]](%[[INVALID_KERNEL]] : i32)
// CHECK: ^[[JOIN]](%[[STATUS:.*]]: i32):
// CHECK-NEXT: llvm.return %[[STATUS]] : i32
// CHECK-NOT: clEnqueueNDRangeKernel(
module attributes {
  dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">,
  udoncl.opencl_user_kernels = {
    kernels = [{buffer_count = 1 : i32, buffer_element_types = ["float32"], id = 1024 : i32, name = "fill", scalar_kinds = ""}],
    public_globals = []
  }
} {
  llvm.mlir.global private unnamed_addr constant @name("fill\00") {addr_space = 0 : i32}
  llvm.mlir.global internal @kernel() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @buffer() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @create(%program: !llvm.ptr) {
    %name = llvm.mlir.addressof @name : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = llvm.mlir.addressof @kernel : !llvm.ptr
    %kernel = llvm.call @clCreateKernel(%program, %name, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    llvm.store %kernel, %slot {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
    llvm.return
  }
  // if (kernel) clReleaseKernel(kernel); kernel = 0;
  llvm.func @dispose() {
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = llvm.mlir.addressof @kernel : !llvm.ptr
    %kernel = llvm.load %slot {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %status = llvm.call @clReleaseKernel(%kernel) : (!llvm.ptr) -> i32
    llvm.store %null, %slot {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
    llvm.return
  }
  llvm.func @run(%queue: !llvm.ptr) -> i32 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c4 = llvm.mlir.constant(4 : i32) : i32
    %c32 = llvm.mlir.constant(32 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = llvm.mlir.addressof @kernel : !llvm.ptr
    %buffer = llvm.mlir.addressof @buffer : !llvm.ptr
    %global = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %c32, %global {alignment = 4 : i64} : i32, !llvm.ptr
    %k0 = llvm.load %slot {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %s0 = llvm.call @clSetKernelArg(%k0, %c0, %c4, %buffer) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    %k1 = llvm.load %slot {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %status = llvm.call @clEnqueueNDRangeKernel(%queue, %k1, %c1, %null, %global, %null, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
  llvm.func @clCreateKernel(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @clReleaseKernel(!llvm.ptr) -> i32
  llvm.func @clSetKernelArg(!llvm.ptr, i32, i32, !llvm.ptr) -> i32
  llvm.func @clEnqueueNDRangeKernel(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
}
