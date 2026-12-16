// RUN: %vrc-opt --vrc-raise-llvm-raw-memory %s | %FileCheck %s --implicit-check-not='udonhl.ptrtoint' --implicit-check-not='arith.cmpi'

// CHECK-DAG: udonhl.ref_cmp
// CHECK-DAG: predicate = "ne"

module {
  llvm.func @managed_nonnull(%array: !llvm.ptr<201>) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr<201>
    %nonnull = llvm.icmp "ne" %array, %null : !llvm.ptr<201>
    llvm.return %nonnull : i1
  }
}
