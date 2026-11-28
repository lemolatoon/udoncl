// RUN: %vrc-opt --split-input-file --vrc-bind-opencl-user-kernel-launches %s | %FileCheck %s

// A clEnqueueNDRangeKernel of a user kernel becomes a call of its runtime
// entry point with the values its clSetKernelArg calls set, loaded right
// after each call; the global work size it passes is recorded by kernel.

// CHECK: udoncl.opencl_user_launch_sizes = {global_sizes = {scale = array<i64: 32, 1, 1>}, unresolved = {}}
// CHECK-NOT: udoncl.opencl_user_kernels
// CHECK-LABEL: llvm.func @run
// CHECK: llvm.call @clSetKernelArg(%{{.*}}, %{{.*}}, %{{.*}}, %[[INPUT:.*]]) :
// CHECK-NEXT: %[[BUFFER0:.*]] = llvm.load %[[INPUT]] {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.call @clSetKernelArg(%{{.*}}, %{{.*}}, %{{.*}}, %[[OUTPUT:.*]]) :
// CHECK-NEXT: %[[BUFFER1:.*]] = llvm.load %[[OUTPUT]] {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.call @clSetKernelArg(%{{.*}}, %{{.*}}, %{{.*}}, %[[FACTOR:.*]]) :
// CHECK-NEXT: %[[SCALAR:.*]] = llvm.load %[[FACTOR]] {alignment = 4 : i64} : !llvm.ptr -> f32
// A handle the Host never clears to 0 needs no check.
// CHECK-NOT: llvm.icmp
// CHECK: %[[STATUS:.*]] = llvm.call @__vrc_enqueue_user_1024_2_scale(%{{.*}}, %[[BUFFER0]], %[[BUFFER1]], %[[SCALAR]], %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, f32, i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-NOT: clEnqueueNDRangeKernel(
// CHECK: llvm.return %[[STATUS]]
// CHECK: llvm.func @__vrc_enqueue_user_1024_2_scale(!llvm.ptr, !llvm.ptr, !llvm.ptr, f32, i32, !llvm.ptr, !llvm.ptr) -> i32
module attributes {
  dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">,
  udoncl.opencl_user_kernels = {
    kernels = [{buffer_count = 2 : i32, buffer_element_types = ["float32", "float32"], id = 1024 : i32, name = "scale", scalar_kinds = "f"}],
    public_globals = []
  }
} {
  llvm.mlir.global private unnamed_addr constant @name("scale\00") {addr_space = 0 : i32}
  llvm.mlir.global internal @kernel() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @input() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @output() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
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
  llvm.func @clCreateKernel(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @run(%queue: !llvm.ptr, %factor: f32) -> i32 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c2 = llvm.mlir.constant(2 : i32) : i32
    %c4 = llvm.mlir.constant(4 : i32) : i32
    %c32 = llvm.mlir.constant(32 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = llvm.mlir.addressof @kernel : !llvm.ptr
    %input = llvm.mlir.addressof @input : !llvm.ptr
    %output = llvm.mlir.addressof @output : !llvm.ptr
    %scalar = llvm.alloca %c1 x f32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %global = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %local = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %factor, %scalar {alignment = 4 : i64} : f32, !llvm.ptr
    llvm.intr.lifetime.start %global : !llvm.ptr
    llvm.store %c32, %global {alignment = 4 : i64} : i32, !llvm.ptr
    llvm.store %c1, %local {alignment = 4 : i64} : i32, !llvm.ptr
    %k0 = llvm.load %slot {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %s0 = llvm.call @clSetKernelArg(%k0, %c0, %c4, %input) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    %k1 = llvm.load %slot {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %s1 = llvm.call @clSetKernelArg(%k1, %c1, %c4, %output) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    %k2 = llvm.load %slot {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %s2 = llvm.call @clSetKernelArg(%k2, %c2, %c4, %scalar) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    %k3 = llvm.load %slot {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %status = llvm.call @clEnqueueNDRangeKernel(%queue, %k3, %c1, %null, %global, %local, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    llvm.intr.lifetime.end %global : !llvm.ptr
    llvm.return %status : i32
  }
  llvm.func @clSetKernelArg(!llvm.ptr, i32, i32, !llvm.ptr) -> i32
  llvm.func @clEnqueueNDRangeKernel(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
}

// -----

// A two-dimensional NDRange copied from a constant global, and a launch of a
// kernel object a helper receives as an argument; a launch of a library
// kernel is no user launch and stays.

// CHECK: udoncl.opencl_user_launch_sizes = {global_sizes = {fill = array<i64: 8192, 4, 1>}, unresolved = {}}
// CHECK-LABEL: llvm.func @launch
// CHECK: llvm.call @__vrc_enqueue_user_1030_1_fill(
// CHECK-LABEL: llvm.func @library
// CHECK: llvm.call @clEnqueueNDRangeKernel(
module attributes {
  dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">,
  udoncl.opencl_user_kernels = {
    kernels = [{buffer_count = 1 : i32, buffer_element_types = ["float32"], id = 1030 : i32, name = "fill", scalar_kinds = "i"}],
    public_globals = []
  }
} {
  llvm.mlir.global private unnamed_addr constant @fill_name("fill\00") {addr_space = 0 : i32}
  llvm.mlir.global private unnamed_addr constant @library_name("udonblas_saxpy\00") {addr_space = 0 : i32}
  llvm.mlir.global private unnamed_addr constant @shape(dense<[8192, 4]> : tensor<2xi32>) {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<2 x i32>
  llvm.mlir.global internal @buffer() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @main(%program: !llvm.ptr, %queue: !llvm.ptr) -> i32 {
    %fill_name = llvm.mlir.addressof @fill_name : !llvm.ptr
    %library_name = llvm.mlir.addressof @library_name : !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %fill = llvm.call @clCreateKernel(%program, %fill_name, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %saxpy = llvm.call @clCreateKernel(%program, %library_name, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %status = llvm.call @launch(%queue, %fill) : (!llvm.ptr, !llvm.ptr) -> i32
    %other = llvm.call @library(%queue, %saxpy) : (!llvm.ptr, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
  llvm.func @launch(%queue: !llvm.ptr, %kernel: !llvm.ptr) -> i32 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c2 = llvm.mlir.constant(2 : i32) : i32
    %c4 = llvm.mlir.constant(4 : i32) : i32
    %c8 = llvm.mlir.constant(8 : i32) : i32
    %c7 = llvm.mlir.constant(7 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %buffer = llvm.mlir.addressof @buffer : !llvm.ptr
    %shape = llvm.mlir.addressof @shape : !llvm.ptr
    %value = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %global = llvm.alloca %c1 x !llvm.array<2 x i32> {alignment = 4 : i64} : (i32) -> !llvm.ptr
    "llvm.intr.memcpy"(%global, %shape, %c8) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
    llvm.store %c7, %value {alignment = 4 : i64} : i32, !llvm.ptr
    %s0 = llvm.call @clSetKernelArg(%kernel, %c0, %c4, %buffer) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    %s1 = llvm.call @clSetKernelArg(%kernel, %c1, %c4, %value) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    %status = llvm.call @clEnqueueNDRangeKernel(%queue, %kernel, %c2, %null, %global, %null, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
  llvm.func @library(%queue: !llvm.ptr, %kernel: !llvm.ptr) -> i32 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c16 = llvm.mlir.constant(16 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %global = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %c16, %global {alignment = 4 : i64} : i32, !llvm.ptr
    %status = llvm.call @clEnqueueNDRangeKernel(%queue, %kernel, %c1, %null, %global, %null, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
  llvm.func @clCreateKernel(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @clSetKernelArg(!llvm.ptr, i32, i32, !llvm.ptr) -> i32
  llvm.func @clEnqueueNDRangeKernel(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
}

// -----

// A global work size the Host computes at run time is recorded as
// unresolved, with the function that passes it.

// CHECK: udoncl.opencl_user_launch_sizes = {global_sizes = {}, unresolved = {fill = "the clEnqueueNDRangeKernel in dynamic passes a work dimension or global work size that is not a compile-time constant"}}
module attributes {
  dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">,
  udoncl.opencl_user_kernels = {
    kernels = [{buffer_count = 1 : i32, buffer_element_types = [""], id = 1024 : i32, name = "fill", scalar_kinds = ""}],
    public_globals = []
  }
} {
  llvm.mlir.global private unnamed_addr constant @fill_name("fill\00") {addr_space = 0 : i32}
  llvm.mlir.global internal @buffer() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @dynamic(%program: !llvm.ptr, %queue: !llvm.ptr, %words: i32) -> i32 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c4 = llvm.mlir.constant(4 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @fill_name : !llvm.ptr
    %buffer = llvm.mlir.addressof @buffer : !llvm.ptr
    %kernel = llvm.call @clCreateKernel(%program, %name, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %global = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %words, %global {alignment = 4 : i64} : i32, !llvm.ptr
    %s0 = llvm.call @clSetKernelArg(%kernel, %c0, %c4, %buffer) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    %status = llvm.call @clEnqueueNDRangeKernel(%queue, %kernel, %c1, %null, %global, %null, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
  llvm.func @clCreateKernel(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @clSetKernelArg(!llvm.ptr, i32, i32, !llvm.ptr) -> i32
  llvm.func @clEnqueueNDRangeKernel(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
}
