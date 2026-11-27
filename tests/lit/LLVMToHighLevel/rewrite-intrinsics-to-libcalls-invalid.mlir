// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-rewrite-intrinsics-to-libcalls %s

// The C function name is taken by a function of another type.
module {
  // expected-note @below {{'floorf' declared here}}
  llvm.func @floorf(i32) -> i32
  llvm.func @user(%x: f32) -> f32 {
    // expected-error @below {{cannot rewrite llvm.intr.floor to a call of 'floorf': the symbol has another type}}
    %r = llvm.intr.floor(%x) : (f32) -> f32
    llvm.return %r : f32
  }
}

// -----

// The C function name is taken by a global.
module {
  // expected-note @below {{'sqrtf' declared here}}
  llvm.mlir.global internal @sqrtf(0.0 : f32) : f32
  llvm.func @user(%x: f32) -> f32 {
    // expected-error @below {{cannot rewrite llvm.intr.sqrt to a call of 'sqrtf': the symbol has another type}}
    %r = llvm.intr.sqrt(%x) : (f32) -> f32
    llvm.return %r : f32
  }
}

// -----

// A C library function implemented with its own intrinsic would call itself.
module {
  llvm.func @ceilf(%x: f32) -> f32 {
    // expected-error @below {{cannot rewrite llvm.intr.ceil to a call of 'ceilf' inside 'ceilf' itself}}
    %r = llvm.intr.ceil(%x) : (f32) -> f32
    llvm.return %r : f32
  }
}

// -----

// A memmove implemented with the memmove intrinsic would call itself.
module {
  llvm.func @memmove(%d: !llvm.ptr, %s: !llvm.ptr, %n: i32) -> !llvm.ptr {
    // expected-error @below {{cannot rewrite llvm.intr.memmove to a call of 'memmove' inside 'memmove' itself}}
    "llvm.intr.memmove"(%d, %s, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
    llvm.return %d : !llvm.ptr
  }
}
