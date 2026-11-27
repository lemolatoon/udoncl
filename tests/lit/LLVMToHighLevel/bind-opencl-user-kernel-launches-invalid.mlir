// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-bind-opencl-user-kernel-launches %s

// A launch of a kernel object that may hold either of two kernels.
module attributes {
  dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">,
  udoncl.opencl_user_kernels = {
    kernels = [{buffer_count = 1 : i32, buffer_element_types = ["float32"], id = 1024 : i32, name = "fill", scalar_kinds = ""},
               {buffer_count = 1 : i32, buffer_element_types = ["float32"], id = 1025 : i32, name = "zero", scalar_kinds = ""}],
    public_globals = []
  }
} {
  llvm.mlir.global private unnamed_addr constant @fill_name("fill\00") {addr_space = 0 : i32}
  llvm.mlir.global private unnamed_addr constant @zero_name("zero\00") {addr_space = 0 : i32}
  llvm.mlir.global internal @buffer() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @either(%program: !llvm.ptr, %queue: !llvm.ptr, %which: i1) -> i32 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c4 = llvm.mlir.constant(4 : i32) : i32
    %c32 = llvm.mlir.constant(32 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %fill_name = llvm.mlir.addressof @fill_name : !llvm.ptr
    %zero_name = llvm.mlir.addressof @zero_name : !llvm.ptr
    %buffer = llvm.mlir.addressof @buffer : !llvm.ptr
    %fill = llvm.call @clCreateKernel(%program, %fill_name, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %zero = llvm.call @clCreateKernel(%program, %zero_name, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %kernel = llvm.select %which, %fill, %zero : i1, !llvm.ptr
    %global = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %c32, %global {alignment = 4 : i64} : i32, !llvm.ptr
    %s0 = llvm.call @clSetKernelArg(%kernel, %c0, %c4, %buffer) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    // expected-error @below {{cannot launch OpenCL kernel fill from either: the clEnqueueNDRangeKernel may launch more than one kernel; create each kernel object with one clCreateKernel of a constant name}}
    %status = llvm.call @clEnqueueNDRangeKernel(%queue, %kernel, %c1, %null, %global, %null, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
  llvm.func @clCreateKernel(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @clSetKernelArg(!llvm.ptr, i32, i32, !llvm.ptr) -> i32
  llvm.func @clEnqueueNDRangeKernel(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
}

// -----

// A global work offset.
module attributes {
  dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">,
  udoncl.opencl_user_kernels = {
    kernels = [{buffer_count = 1 : i32, buffer_element_types = ["float32"], id = 1024 : i32, name = "fill", scalar_kinds = ""}],
    public_globals = []
  }
} {
  llvm.mlir.global private unnamed_addr constant @fill_name("fill\00") {addr_space = 0 : i32}
  llvm.mlir.global internal @buffer() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @offset(%program: !llvm.ptr, %queue: !llvm.ptr) -> i32 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c4 = llvm.mlir.constant(4 : i32) : i32
    %c32 = llvm.mlir.constant(32 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @fill_name : !llvm.ptr
    %buffer = llvm.mlir.addressof @buffer : !llvm.ptr
    %kernel = llvm.call @clCreateKernel(%program, %name, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %global = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %c32, %global {alignment = 4 : i64} : i32, !llvm.ptr
    %s0 = llvm.call @clSetKernelArg(%kernel, %c0, %c4, %buffer) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    // expected-error @below {{cannot launch OpenCL kernel fill from offset: a global work offset is not supported}}
    %status = llvm.call @clEnqueueNDRangeKernel(%queue, %kernel, %c1, %global, %global, %null, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
  llvm.func @clCreateKernel(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @clSetKernelArg(!llvm.ptr, i32, i32, !llvm.ptr) -> i32
  llvm.func @clEnqueueNDRangeKernel(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
}

// -----

// An argument no clSetKernelArg sets, and one set with eight bytes.
module attributes {
  dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">,
  udoncl.opencl_user_kernels = {
    kernels = [{buffer_count = 1 : i32, buffer_element_types = ["float32"], id = 1024 : i32, name = "fill", scalar_kinds = "f"}],
    public_globals = []
  }
} {
  llvm.mlir.global private unnamed_addr constant @fill_name("fill\00") {addr_space = 0 : i32}
  llvm.mlir.global internal @buffer() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @unset(%program: !llvm.ptr, %queue: !llvm.ptr) -> i32 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c4 = llvm.mlir.constant(4 : i32) : i32
    %c32 = llvm.mlir.constant(32 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @fill_name : !llvm.ptr
    %buffer = llvm.mlir.addressof @buffer : !llvm.ptr
    %kernel = llvm.call @clCreateKernel(%program, %name, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %global = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %c32, %global {alignment = 4 : i64} : i32, !llvm.ptr
    %s0 = llvm.call @clSetKernelArg(%kernel, %c0, %c4, %buffer) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    // expected-error @below {{cannot launch OpenCL kernel fill from unset: argument 1 is not set by a clSetKernelArg in the same function}}
    %status = llvm.call @clEnqueueNDRangeKernel(%queue, %kernel, %c1, %null, %global, %null, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
  llvm.func @clCreateKernel(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @clSetKernelArg(!llvm.ptr, i32, i32, !llvm.ptr) -> i32
  llvm.func @clEnqueueNDRangeKernel(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
}

// -----

module attributes {
  dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">,
  udoncl.opencl_user_kernels = {
    kernels = [{buffer_count = 1 : i32, buffer_element_types = ["float32"], id = 1024 : i32, name = "fill", scalar_kinds = ""}],
    public_globals = []
  }
} {
  llvm.mlir.global private unnamed_addr constant @fill_name("fill\00") {addr_space = 0 : i32}
  llvm.mlir.global internal @buffer() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @wide(%program: !llvm.ptr, %queue: !llvm.ptr) -> i32 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c8 = llvm.mlir.constant(8 : i32) : i32
    %c32 = llvm.mlir.constant(32 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @fill_name : !llvm.ptr
    %buffer = llvm.mlir.addressof @buffer : !llvm.ptr
    %kernel = llvm.call @clCreateKernel(%program, %name, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %global = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %c32, %global {alignment = 4 : i64} : i32, !llvm.ptr
    %s0 = llvm.call @clSetKernelArg(%kernel, %c0, %c8, %buffer) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    // expected-error @below {{cannot launch OpenCL kernel fill from wide: clSetKernelArg of argument 0 must pass four bytes}}
    %status = llvm.call @clEnqueueNDRangeKernel(%queue, %kernel, %c1, %null, %global, %null, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
  llvm.func @clCreateKernel(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @clSetKernelArg(!llvm.ptr, i32, i32, !llvm.ptr) -> i32
  llvm.func @clEnqueueNDRangeKernel(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
}

// -----

// A UDONCL_PUBLIC(int) variable passed to a float buffer argument.
module attributes {
  dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">,
  udoncl.opencl_user_kernels = {
    kernels = [{buffer_count = 1 : i32, buffer_element_types = ["float32"], id = 1024 : i32, name = "fill", scalar_kinds = ""}],
    public_globals = [{element_type = "int32", symbol = "values"}]
  }
} {
  llvm.mlir.global private unnamed_addr constant @fill_name("fill\00") {addr_space = 0 : i32}
  llvm.mlir.global internal @values() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @public(%program: !llvm.ptr, %queue: !llvm.ptr) -> i32 {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c4 = llvm.mlir.constant(4 : i32) : i32
    %c32 = llvm.mlir.constant(32 : i32) : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %name = llvm.mlir.addressof @fill_name : !llvm.ptr
    %values = llvm.mlir.addressof @values : !llvm.ptr
    %kernel = llvm.call @clCreateKernel(%program, %name, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %global = llvm.alloca %c1 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %c32, %global {alignment = 4 : i64} : i32, !llvm.ptr
    %s0 = llvm.call @clSetKernelArg(%kernel, %c0, %c4, %values) : (!llvm.ptr, i32, i32, !llvm.ptr) -> i32
    // expected-error @below {{UDONCL_PUBLIC(int) variable values is passed to argument 0 of OpenCL kernel fill, a float buffer}}
    %status = llvm.call @clEnqueueNDRangeKernel(%queue, %kernel, %c1, %null, %global, %null, %c0, %null, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
    llvm.return %status : i32
  }
  llvm.func @clCreateKernel(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @clSetKernelArg(!llvm.ptr, i32, i32, !llvm.ptr) -> i32
  llvm.func @clEnqueueNDRangeKernel(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
}
