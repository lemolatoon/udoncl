// RUN: %vrc-opt --vrc-raise-llvm-memory %s | %FileCheck %s --implicit-check-not='llvm.getelementptr'

// CHECK-DAG: memref<64xi32>
// CHECK-DAG: memref.store

module {
  llvm.func @bounded_runtime_copy(%count: i32, %value: i32) {
    %zero = llvm.mlir.constant(0 : i32) : i32
    %one = llvm.mlir.constant(1 : i32) : i32
    %capacity = llvm.mlir.constant(64 : i32) : i32
    %storage = llvm.alloca %one x !llvm.array<64 x i32> {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %nonzero = llvm.icmp "ne" %count, %zero : i32
    llvm.cond_br %nonzero, ^upper, ^exit
  ^upper:
    %remaining = llvm.sub %capacity, %count overflow<nuw> : i32
    %fits = llvm.icmp "uge" %remaining, %zero : i32
    llvm.cond_br %fits, ^loop(%zero : i32), ^exit
  ^loop(%index: i32):
    %element = llvm.getelementptr inbounds|nuw %storage[%index] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    llvm.store %value, %element {alignment = 4 : i64} : i32, !llvm.ptr
    %next = llvm.add %index, %one overflow<nsw, nuw> : i32
    %more = llvm.icmp "ult" %next, %count : i32
    llvm.cond_br %more, ^latch, ^exit
  ^latch:
    %continue = llvm.icmp "eq" %zero, %zero : i32
    llvm.cond_br %continue, ^loop(%next : i32), ^exit
  ^exit:
    llvm.return
  }
}
