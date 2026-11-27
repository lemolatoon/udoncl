// RUN: %vrc-opt --vrc-raise-llvm-memory %s | %FileCheck %s
// XFAIL: *

// A two-dimensional constant table is a flat memref of its elements, and its
// initial value is the flat sequence of its rows.

// CHECK: memref.global "private" constant @rows : memref<8xf32> = dense<[0.000000e+00, 1.500000e+00, 2.500000e+00, 3.500000e+00, 1.000000e+01, 1.150000e+01, 1.250000e+01, 1.350000e+01]> {alignment = 4 : i64}
// CHECK-LABEL: llvm.func @second_row
// CHECK: %[[ROWS:.*]] = memref.get_global @rows : memref<8xf32>
// CHECK: %[[ROW:.*]] = arith.constant 4 : index
// CHECK: %[[COLUMN:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK: %[[INDEX:.*]] = arith.addi %[[ROW]], %[[COLUMN]] : index
// CHECK: memref.load %[[ROWS]][%[[INDEX]]] {{.*}} : memref<8xf32>
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">} {
  llvm.mlir.global internal unnamed_addr constant @rows(dense<[[0.000000e+00, 1.500000e+00, 2.500000e+00, 3.500000e+00], [1.000000e+01, 1.150000e+01, 1.250000e+01, 1.350000e+01]]> : tensor<2x4xf32>) {addr_space = 0 : i32, alignment = 4 : i64, dso_local} : !llvm.array<2 x array<4 x f32>>
  // rows[1][column & 3]
  llvm.func @second_row(%column: i32) -> f32 {
    %c3 = llvm.mlir.constant(3 : i32) : i32
    %c16 = llvm.mlir.constant(16 : i32) : i32
    %rows = llvm.mlir.addressof @rows : !llvm.ptr
    %row = llvm.getelementptr inbounds|nuw %rows[%c16] : (!llvm.ptr, i32) -> !llvm.ptr, i8
    %masked = llvm.and %column, %c3 : i32
    %site = llvm.getelementptr inbounds|nuw %row[%masked] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    %value = llvm.load %site {alignment = 4 : i64} : !llvm.ptr -> f32
    llvm.return %value : f32
  }
}
