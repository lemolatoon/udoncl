// RUN: %vrc-opt --split-input-file --vrc-expand-scalar-intrinsics %s | %FileCheck %s

// Clang uses llvm.umul.with.overflow for checked allocation-size arithmetic.
// Its structure result cannot cross the scalar Host recovery, so the
// product and the overflow bit are computed from the zero-extended operands
// in i64.

// CHECK-LABEL: llvm.func @unsigned_multiply_word(
// CHECK-SAME: %[[LHS:[^:]+]]: i32, %[[RHS:[^:]+]]: i32)
// CHECK-NOT: umul.with.overflow
// CHECK-DAG: %[[WIDE_LHS:.+]] = llvm.zext %[[LHS]] : i32 to i64
// CHECK-DAG: %[[WIDE_RHS:.+]] = llvm.zext %[[RHS]] : i32 to i64
// CHECK: %[[WIDE:.+]] = llvm.mul %[[WIDE_LHS]], %[[WIDE_RHS]] : i64
// CHECK-NEXT: %[[PRODUCT:.+]] = llvm.trunc %[[WIDE]] : i64 to i32
// CHECK-NEXT: %[[MAXIMUM:.+]] = llvm.mlir.constant(4294967295 : i64) : i64
// CHECK-NEXT: %[[OVERFLOW:.+]] = llvm.icmp "ugt" %[[WIDE]], %[[MAXIMUM]] : i64
// CHECK-NOT: llvm.extractvalue
// CHECK: llvm.select %[[OVERFLOW]], %{{.+}}, %[[PRODUCT]] : i1, i32
llvm.func @unsigned_multiply_word(%lhs: i32, %rhs: i32) -> i32 {
  %pair = "llvm.intr.umul.with.overflow"(%lhs, %rhs) : (i32, i32) -> !llvm.struct<(i32, i1)>
  %product = llvm.extractvalue %pair[0] : !llvm.struct<(i32, i1)>
  %overflow = llvm.extractvalue %pair[1] : !llvm.struct<(i32, i1)>
  %zero = llvm.mlir.constant(0 : i32) : i32
  %result = llvm.select %overflow, %zero, %product : i1, i32
  llvm.return %result : i32
}

// -----

// A structure with another user keeps the intrinsic, which the scalar
// recovery then rejects.

// CHECK-LABEL: llvm.func @escaping_structure(
// CHECK: "llvm.intr.umul.with.overflow"
llvm.func @escaping_structure(%lhs: i32, %rhs: i32) -> !llvm.struct<(i32, i1)> {
  %pair = "llvm.intr.umul.with.overflow"(%lhs, %rhs) : (i32, i32) -> !llvm.struct<(i32, i1)>
  llvm.return %pair : !llvm.struct<(i32, i1)>
}
