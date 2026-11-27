// Udon extern stubs for the float math the Host calls. Only the stubs the
// Host references are linked.
module {
  llvm.func @sqrtf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @udoncl_test_unused(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Abs__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
}
