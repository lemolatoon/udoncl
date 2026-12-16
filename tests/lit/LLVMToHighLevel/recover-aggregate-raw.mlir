// RUN: %vrc-opt --vrc-raise-llvm-memory=allow-raw-fallback=true --vrc-raise-llvm-raw-memory --vrc-raise-llvm-to-scalar %s | %FileCheck %s --implicit-check-not='{{^ +llvm.func +@}}' --implicit-check-not='llvm.call ' --implicit-check-not='llvm.return' --implicit-check-not='llvm.intr.memcpy' --implicit-check-not='llvm.icmp' --implicit-check-not='llvm.mlir.global' --implicit-check-not='builtin.unrealized_conversion_cast'

// CHECK-DAG: initial_value = array<i8:
// CHECK-DAG: udonhl.memcpy
// CHECK-DAG: udonhl.inttoptr
// CHECK-DAG: udonhl.ptrtoint
// CHECK-DAG: cf.cond_br
// CHECK-DAG: cf.br
// CHECK-DAG: call @choose

module {
  llvm.mlir.global internal @seed() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.struct<packed (f32, array<3 x f32>)> {
    %zeros = llvm.mlir.constant(dense<0.000000e+00> : tensor<3xf32>) : !llvm.array<3 x f32>
    %value = llvm.mlir.constant(2.000000e+00 : f32) : f32
    %undef = llvm.mlir.undef : !llvm.struct<packed (f32, array<3 x f32>)>
    %head = llvm.insertvalue %value, %undef[0] : !llvm.struct<packed (f32, array<3 x f32>)>
    %result = llvm.insertvalue %zeros, %head[1] : !llvm.struct<packed (f32, array<3 x f32>)>
    llvm.return %result : !llvm.struct<packed (f32, array<3 x f32>)>
  }
  llvm.func internal @choose(%condition: i1, %source: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.cond_br %condition, ^left, ^right
  ^left:
    llvm.br ^join(%source : !llvm.ptr)
  ^right:
    llvm.br ^join(%null : !llvm.ptr)
  ^join(%selected: !llvm.ptr):
    llvm.return %selected : !llvm.ptr
  }
  llvm.func @copy(%condition: i1, %source: !llvm.ptr) -> i1 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %bytes = llvm.mlir.constant(16 : i64) : i64
    %destination = llvm.alloca %one x !llvm.array<4 x i32> {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %selected = llvm.call @choose(%condition, %source) : (i1, !llvm.ptr) -> !llvm.ptr
    "llvm.intr.memcpy"(%destination, %selected, %bytes) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    %nonnull = llvm.icmp "ne" %selected, %null : !llvm.ptr
    llvm.return %nonnull : i1
  }
}
