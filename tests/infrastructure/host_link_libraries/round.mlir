// A second Host link library, named by the aggregate Host library.
module {
  llvm.func @round_down(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Floor__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
}
