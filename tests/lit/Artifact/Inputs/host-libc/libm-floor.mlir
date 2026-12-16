module {
  llvm.func @floor_down(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Floor__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
}
