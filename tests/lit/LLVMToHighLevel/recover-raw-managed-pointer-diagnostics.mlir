// RUN: %vrc-opt --vrc-raise-llvm-raw-memory --split-input-file --verify-diagnostics %s

module {
  llvm.func @invalid_managed_ptrtoint(%array: !llvm.ptr<201>) -> i32 {
    // expected-error@+2 {{cannot recover raw memory for llvm.ptrtoint: object reference cannot be converted to an integer address}}
    // expected-error@+1 {{failed to legalize operation 'llvm.ptrtoint' that was explicitly marked illegal}}
    %integer = llvm.ptrtoint %array : !llvm.ptr<201> to i32
    llvm.return %integer : i32
  }
}

// -----

module {
  llvm.func @invalid_managed_cast(%raw: !llvm.ptr<4>) -> !llvm.ptr<201> {
    // expected-error@+2 {{cannot recover raw memory for llvm.addrspacecast: only null pointer address-space casts are supported}}
    // expected-error@+1 {{failed to legalize operation 'llvm.addrspacecast' that was explicitly marked illegal}}
    %managed = llvm.addrspacecast %raw : !llvm.ptr<4> to !llvm.ptr<201>
    llvm.return %managed : !llvm.ptr<201>
  }
}
