module {
  llvm.func @sqrtf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @floorf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Floor__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @fmaxf(%x: f32, %y: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Max__SystemSingle_SystemSingle__SystemSingle"(%x, %y) : (f32, f32) -> f32
    llvm.return %r : f32
  }
}
