// RUN: %vrc-opt --vrc-raise-llvm-raw-memory %s | %FileCheck %s

// A pointer-typed initializer that is an integer constant cast to a pointer
// (a C `(int *)16`, or the id of a function that
// vrc-lower-host-function-pointers gives every function address) is that
// integer: a word of the raw image, or the initial value of a pointer
// global. It needs no relocation.
// CHECK: "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, constant, initial_value = array<i8: 3, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, -2, -1, -1, -1>, linkage = "internal", storage_type = !llvm.struct<"struct.ops", (ptr, i32, ptr, ptr)>, sym_name = "ops"}>
// CHECK-NOT: relocations
// CHECK: "udonhl.global"() <{address_space = 0 : i32, alignment = 4 : i64, initial_value = 2 : i32, linkage = "internal", storage_type = !udonhl.ptr<0>, sym_name = "current"}>
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.mlir.global internal constant @ops() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.struct<"struct.ops", (ptr, i32, ptr, ptr)> {
    %0 = llvm.mlir.undef : !llvm.struct<"struct.ops", (ptr, i32, ptr, ptr)>
    %1 = llvm.mlir.constant(3 : i32) : i32
    %2 = llvm.inttoptr %1 : i32 to !llvm.ptr
    %3 = llvm.insertvalue %2, %0[0] : !llvm.struct<"struct.ops", (ptr, i32, ptr, ptr)>
    %4 = llvm.mlir.constant(7 : i32) : i32
    %5 = llvm.insertvalue %4, %3[1] : !llvm.struct<"struct.ops", (ptr, i32, ptr, ptr)>
    %6 = llvm.mlir.zero : !llvm.ptr
    %7 = llvm.insertvalue %6, %5[2] : !llvm.struct<"struct.ops", (ptr, i32, ptr, ptr)>
    %8 = llvm.mlir.constant(-2 : i32) : i32
    %9 = llvm.inttoptr %8 : i32 to !llvm.ptr
    %10 = llvm.insertvalue %9, %7[3] : !llvm.struct<"struct.ops", (ptr, i32, ptr, ptr)>
    llvm.return %10 : !llvm.struct<"struct.ops", (ptr, i32, ptr, ptr)>
  }
  llvm.mlir.global internal @current() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %0 = llvm.mlir.constant(2 : i32) : i32
    %1 = llvm.inttoptr %0 : i32 to !llvm.ptr
    llvm.return %1 : !llvm.ptr
  }
}
