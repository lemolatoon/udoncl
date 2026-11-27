// RUN: %vrc-opt --vrc-raise-llvm-memory %s | %FileCheck %s
// XFAIL: *

// A loop from a constant start whose increment exits on `icmp eq` with a
// bound (clang's latch of `while (++i != n)` and of a rotated
// `for (i = 0; i != n; ++i)`) runs the index up to the bound minus one; one
// that continues on `icmp ne` of the index itself runs it up to the bound.

// CHECK-LABEL: llvm.func @exit_on_equal
// CHECK: memref.store %{{.*}}, %{{.*}}[%{{.*}}] {{.*}} : memref<16xi32>
// CHECK-NOT: llvm.getelementptr
// CHECK-NOT: llvm.store
// CHECK-LABEL: llvm.func @continue_on_unequal
// CHECK: memref.store %{{.*}}, %{{.*}}[%{{.*}}] {{.*}} : memref<16xi32>
// CHECK-NOT: llvm.getelementptr
// CHECK-NOT: llvm.store
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.mlir.global internal unnamed_addr @values(dense<0> : tensor<16xi32>) {addr_space = 0 : i32, alignment = 4 : i64, dso_local} : !llvm.array<16 x i32>
  // do { values[i] = seed + i; ++i; } while (i != 16);
  llvm.func @exit_on_equal(%seed: i32) {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c16 = llvm.mlir.constant(16 : i32) : i32
    %values = llvm.mlir.addressof @values : !llvm.ptr
    llvm.br ^store(%c0 : i32)
  ^store(%index: i32):
    %value = llvm.add %index, %seed overflow<nsw> : i32
    %slot = llvm.getelementptr inbounds|nuw %values[%index] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    llvm.store %value, %slot {alignment = 4 : i64} : i32, !llvm.ptr
    %next = llvm.add %index, %c1 overflow<nsw, nuw> : i32
    %done = llvm.icmp "eq" %next, %c16 : i32
    llvm.cond_br %done, ^exit, ^store(%next : i32)
  ^exit:
    llvm.return
  }
  // do { values[i] = seed; } while (i++ != 15);
  llvm.func @continue_on_unequal(%seed: i32) {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c15 = llvm.mlir.constant(15 : i32) : i32
    %values = llvm.mlir.addressof @values : !llvm.ptr
    llvm.br ^store(%c0 : i32)
  ^store(%index: i32):
    %slot = llvm.getelementptr inbounds|nuw %values[%index] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    llvm.store %seed, %slot {alignment = 4 : i64} : i32, !llvm.ptr
    %next = llvm.add %index, %c1 overflow<nsw, nuw> : i32
    %more = llvm.icmp "ne" %index, %c15 : i32
    llvm.cond_br %more, ^store(%next : i32), ^exit
  ^exit:
    llvm.return
  }
}
