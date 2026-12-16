// RUN: %vrc-opt --vrc-raise-llvm-raw-memory %s | %FileCheck %s --implicit-check-not='llvm.addrspacecast'

// CHECK-DAG: !udonhl.ptr<201>

module {
  llvm.func @managed_null() -> !llvm.ptr<201> {
    %null = llvm.mlir.zero : !llvm.ptr<4>
    %managed = llvm.addrspacecast %null : !llvm.ptr<4> to !llvm.ptr<201>
    llvm.return %managed : !llvm.ptr<201>
  }
}
