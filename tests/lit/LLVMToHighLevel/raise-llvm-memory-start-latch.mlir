// RUN: %vrc-opt --vrc-raise-llvm-memory %s | %FileCheck %s
// XFAIL: *

// clang's latch of a two-iteration `for (row = 0; row < 2u; ++row)` continues
// while the index equals its start (`icmp eq %row, 0`): the index is its start
// and then the start plus one. A latch that continues while the incremented
// index equals a bound, or that exits on `icmp ne` of the index and its start,
// bounds the index the same way.

// CHECK-LABEL: llvm.func @continue_on_start
// CHECK: memref.store %{{.*}}, %{{.*}}[%{{.*}}] {{.*}} : memref<4xi32>
// CHECK-NOT: llvm.getelementptr
// CHECK-NOT: llvm.store
// CHECK-LABEL: llvm.func @continue_on_next
// CHECK: memref.store %{{.*}}, %{{.*}}[%{{.*}}] {{.*}} : memref<4xi32>
// CHECK-NOT: llvm.getelementptr
// CHECK-NOT: llvm.store
// CHECK-LABEL: llvm.func @exit_off_start
// CHECK: memref.store %{{.*}}, %{{.*}}[%{{.*}}] {{.*}} : memref<4xi32>
// CHECK-NOT: llvm.getelementptr
// CHECK-NOT: llvm.store
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.mlir.global internal unnamed_addr @values(dense<0> : tensor<4xi32>) {addr_space = 0 : i32, alignment = 4 : i64, dso_local} : !llvm.array<4 x i32>
  // for (row = 0; row < 2u; ++row) values[row] = seed;
  llvm.func @continue_on_start(%seed: i32) {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %values = llvm.mlir.addressof @values : !llvm.ptr
    llvm.br ^store(%c0 : i32)
  ^store(%row: i32):
    %slot = llvm.getelementptr inbounds|nuw %values[%row] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    llvm.store %seed, %slot {alignment = 4 : i64} : i32, !llvm.ptr
    %next = llvm.add %row, %c1 overflow<nsw, nuw> : i32
    %again = llvm.icmp "eq" %row, %c0 : i32
    llvm.cond_br %again, ^store(%next : i32), ^exit
  ^exit:
    llvm.return
  }
  // The same loop continuing while the incremented index equals 1.
  llvm.func @continue_on_next(%seed: i32) {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %values = llvm.mlir.addressof @values : !llvm.ptr
    llvm.br ^store(%c0 : i32)
  ^store(%row: i32):
    %slot = llvm.getelementptr inbounds|nuw %values[%row] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    llvm.store %seed, %slot {alignment = 4 : i64} : i32, !llvm.ptr
    %next = llvm.add %row, %c1 overflow<nsw, nuw> : i32
    %again = llvm.icmp "eq" %next, %c1 : i32
    llvm.cond_br %again, ^store(%next : i32), ^exit
  ^exit:
    llvm.return
  }
  // for (row = 2; row < 4u; ++row) values[row] = seed;
  llvm.func @exit_off_start(%seed: i32) {
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c2 = llvm.mlir.constant(2 : i32) : i32
    %values = llvm.mlir.addressof @values : !llvm.ptr
    llvm.br ^store(%c2 : i32)
  ^store(%row: i32):
    %slot = llvm.getelementptr inbounds|nuw %values[%row] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    llvm.store %seed, %slot {alignment = 4 : i64} : i32, !llvm.ptr
    %next = llvm.add %row, %c1 overflow<nsw, nuw> : i32
    %stop = llvm.icmp "ne" %row, %c2 : i32
    llvm.cond_br %stop, ^exit, ^store(%next : i32)
  ^exit:
    llvm.return
  }
}
