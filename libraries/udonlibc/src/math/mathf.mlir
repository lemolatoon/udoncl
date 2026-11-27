// The <math.h> functions of UdonLibC that call UnityEngineMathf externs.
// libraries/udonlibc builds this module into the Host link library
// udonlibc-mathf.mlirbc, next to udonlibc.mlirbc, which defines the functions
// implemented in C; the two define disjoint symbols.
//
// Mathf computes in System.Math double precision and rounds to float.
// Mathf.Round rounds halfway cases to even, so it implements rintf (roundf is
// implemented in C). fminf and fmaxf are implemented in C as well: Mathf.Max
// and Mathf.Min return their second operand when the comparison is false, so
// Mathf.Max(1, NaN) is NaN instead of 1.
module {
  llvm.func @acosf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Acos__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @asinf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Asin__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @atanf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Atan__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @cosf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Cos__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @sinf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Sin__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @tanf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Tan__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @expf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Exp__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @logf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Log__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @log10f(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Log10__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @sqrtf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @ceilf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Ceil__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @floorf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Floor__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @fabsf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Abs__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @rintf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Round__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  // nearbyintf differs from rintf only in not raising the inexact
  // exception, and the Host has no floating-point environment.
  llvm.func @nearbyintf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Round__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @atan2f(%x: f32, %y: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Atan2__SystemSingle_SystemSingle__SystemSingle"(%x, %y) : (f32, f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @powf(%x: f32, %y: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Pow__SystemSingle_SystemSingle__SystemSingle"(%x, %y) : (f32, f32) -> f32
    llvm.return %r : f32
  }
  // 2^x as Mathf.Pow(2, x): exact for integral x in range.
  llvm.func @exp2f(%x: f32) -> f32 {
    %two = llvm.mlir.constant(2.000000e+00 : f32) : f32
    %r = udonhl.extern_call "UnityEngineMathf.__Pow__SystemSingle_SystemSingle__SystemSingle"(%two, %x) : (f32, f32) -> f32
    llvm.return %r : f32
  }
  // log2(x) as Mathf.Log(x, 2), the quotient of the double logarithms.
  llvm.func @log2f(%x: f32) -> f32 {
    %two = llvm.mlir.constant(2.000000e+00 : f32) : f32
    %r = udonhl.extern_call "UnityEngineMathf.__Log__SystemSingle_SystemSingle__SystemSingle"(%x, %two) : (f32, f32) -> f32
    llvm.return %r : f32
  }
}
