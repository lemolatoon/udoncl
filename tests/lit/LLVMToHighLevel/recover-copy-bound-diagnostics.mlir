// RUN: %vrc-opt --vrc-raise-llvm-memory --split-input-file --verify-diagnostics %s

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
    llvm.br ^loop(%zero : i32)
  ^loop(%index: i32):
    // expected-error@+1 {{cannot recover memory for llvm.getelementptr in @bounded_runtime_copy: GEP index bounds are not proven without signed overflow}}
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

// -----

module {
  llvm.func @bounded_runtime_copy(%count: i32, %value: i32) {
    %zero = llvm.mlir.constant(0 : i32) : i32
    %one = llvm.mlir.constant(1 : i32) : i32
    %capacity = llvm.mlir.constant(65 : i32) : i32
    %storage = llvm.alloca %one x !llvm.array<64 x i32> {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %nonzero = llvm.icmp "ne" %count, %zero : i32
    llvm.cond_br %nonzero, ^upper, ^exit
  ^upper:
    %too_large = llvm.icmp "ugt" %count, %capacity : i32
    llvm.cond_br %too_large, ^exit, ^loop(%zero : i32)
  ^loop(%index: i32):
    %element = llvm.getelementptr inbounds|nuw %storage[%index] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    // expected-error@+1 {{cannot recover memory for llvm.store in @bounded_runtime_copy: load/store bounds are not proven inside the allocation}}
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
