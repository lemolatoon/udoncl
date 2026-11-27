// Host library with LLVM aliases and comdats for the vrc-link-host-libraries
// tests (not a test itself).
module {
  llvm.mlir.global external @storage(0 : i32) {addr_space = 0 : i32, alignment = 4 : i64} : i32
  llvm.mlir.alias external @aliased : i32 {
    %p = llvm.mlir.addressof @storage : !llvm.ptr
    llvm.return %p : !llvm.ptr
  }

  llvm.comdat @__llvm_global_comdat {
    llvm.comdat_selector @folded any
  }
  llvm.func @folded() comdat(@__llvm_global_comdat::@folded) {
    llvm.return
  }
}
