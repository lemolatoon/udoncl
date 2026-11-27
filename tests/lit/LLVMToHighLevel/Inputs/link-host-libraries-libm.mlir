// Second host library for the vrc-link-host-libraries tests (not a test
// itself). @abs is also defined by link-host-libraries-libc.mlir.
module {
  llvm.func @sqrtf(%x: f32) -> f32 {
    llvm.return %x : f32
  }
  llvm.func @abs(%x: i32) -> i32 {
    %zero = llvm.mlir.constant(0 : i32) : i32
    %negated = llvm.sub %zero, %x : i32
    llvm.return %negated : i32
  }
}
