// RUN: %vrc-opt --vrc-raise-llvm-memory %s | %FileCheck %s
// XFAIL: *

// clang emits `sites[4 + (column & 3)]` as a GEP of four-byte elements by the
// column followed by a constant i8 GEP of 16 bytes. A constant byte offset
// that is a whole number of table elements is that many elements.

// CHECK-LABEL: llvm.func @second_row
// CHECK: %[[TABLE:.*]] = memref.get_global @sites : memref<8xf32>
// CHECK: %[[OFFSET:.*]] = arith.constant 4 : index
// CHECK: %[[COLUMN:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK: %[[INDEX:.*]] = arith.addi %[[OFFSET]], %[[COLUMN]] : index
// CHECK: memref.load %[[TABLE]][%[[INDEX]]] {{.*}} : memref<8xf32>
// CHECK-NOT: llvm.getelementptr
// CHECK-NOT: llvm.load
// CHECK-LABEL: llvm.func @shifted
// CHECK: %[[SHIFTED:.*]] = memref.get_global @sites : memref<8xf32>
// CHECK: %[[START:.*]] = arith.constant 2 : index
// CHECK: %[[MASKED:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK: %[[SITE:.*]] = arith.addi %[[START]], %[[MASKED]] : index
// CHECK: memref.load %[[SHIFTED]][%[[SITE]]] {{.*}} : memref<8xf32>
// CHECK-NOT: llvm.getelementptr
// CHECK-NOT: llvm.load
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.mlir.global internal unnamed_addr constant @sites(dense<[0.000000e+00, 1.500000e+00, 2.500000e+00, 3.500000e+00, 1.000000e+01, 1.150000e+01, 1.250000e+01, 1.350000e+01]> : tensor<8xf32>) {addr_space = 0 : i32, alignment = 4 : i64, dso_local} : !llvm.array<8 x f32>
  llvm.func @second_row(%column: i32) -> f32 {
    %c3 = llvm.mlir.constant(3 : i32) : i32
    %c16 = llvm.mlir.constant(16 : i32) : i32
    %sites = llvm.mlir.addressof @sites : !llvm.ptr
    %masked = llvm.and %column, %c3 : i32
    %site = llvm.getelementptr inbounds|nuw %sites[%masked] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    %row = llvm.getelementptr inbounds|nuw %site[%c16] : (!llvm.ptr, i32) -> !llvm.ptr, i8
    %value = llvm.load %row {alignment = 4 : i64} : !llvm.ptr -> f32
    llvm.return %value : f32
  }
  // `const float *start = sites + 2; start[column & 3]`: the constant i8 GEP
  // of 8 bytes comes first.
  llvm.func @shifted(%column: i32) -> f32 {
    %c3 = llvm.mlir.constant(3 : i32) : i32
    %c8 = llvm.mlir.constant(8 : i32) : i32
    %sites = llvm.mlir.addressof @sites : !llvm.ptr
    %start = llvm.getelementptr inbounds|nuw %sites[%c8] : (!llvm.ptr, i32) -> !llvm.ptr, i8
    %masked = llvm.and %column, %c3 : i32
    %site = llvm.getelementptr inbounds|nuw %start[%masked] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    %value = llvm.load %site {alignment = 4 : i64} : !llvm.ptr -> f32
    llvm.return %value : f32
  }
}
