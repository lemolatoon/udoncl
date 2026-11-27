// RUN: %vrc-opt --split-input-file --vrc-rewrite-intrinsics-to-libcalls %s | %FileCheck %s

// Clang emits the f32 C math functions that cannot set errno (floorf, fmaxf,
// ...) as LLVM intrinsics. The rewrite turns every scalar f32 math intrinsic
// back into a call of its C library function and declares the function, so
// that a Host link library resolves it like any other C call.

// CHECK-LABEL: module {
// CHECK-DAG: llvm.func @floorf(f32) -> f32
// CHECK-DAG: llvm.func @ceilf(f32) -> f32
// CHECK-DAG: llvm.func @truncf(f32) -> f32
// CHECK-DAG: llvm.func @roundf(f32) -> f32
// CHECK-DAG: llvm.func @rintf(f32) -> f32
// CHECK-DAG: llvm.func @sqrtf(f32) -> f32
// CHECK-DAG: llvm.func @expf(f32) -> f32
// CHECK-DAG: llvm.func @exp2f(f32) -> f32
// CHECK-DAG: llvm.func @logf(f32) -> f32
// CHECK-DAG: llvm.func @log2f(f32) -> f32
// CHECK-DAG: llvm.func @log10f(f32) -> f32
// CHECK-DAG: llvm.func @sinf(f32) -> f32
// CHECK-DAG: llvm.func @cosf(f32) -> f32
// CHECK-DAG: llvm.func @tanf(f32) -> f32
// CHECK-DAG: llvm.func @fmaxf(f32, f32) -> f32
// CHECK-DAG: llvm.func @fminf(f32, f32) -> f32
// CHECK-DAG: llvm.func @powf(f32, f32) -> f32
// CHECK-DAG: llvm.func @copysignf(f32, f32) -> f32
// CHECK-DAG: llvm.func @fmaf(f32, f32, f32) -> f32
// CHECK-LABEL: llvm.func @unary(
// CHECK-SAME: %[[X:.+]]: f32)
// CHECK: %[[FLOOR:.+]] = llvm.call @floorf(%[[X]]) : (f32) -> f32
// CHECK: %[[CEIL:.+]] = llvm.call @ceilf(%[[FLOOR]]) : (f32) -> f32
// CHECK: %[[TRUNC:.+]] = llvm.call @truncf(%[[CEIL]]) : (f32) -> f32
// CHECK: %[[ROUND:.+]] = llvm.call @roundf(%[[TRUNC]]) : (f32) -> f32
// CHECK: %[[EVEN:.+]] = llvm.call @rintf(%[[ROUND]]) : (f32) -> f32
// CHECK: %[[RINT:.+]] = llvm.call @rintf(%[[EVEN]]) : (f32) -> f32
// CHECK: %[[NEARBY:.+]] = llvm.call @rintf(%[[RINT]]) : (f32) -> f32
// CHECK: %[[SQRT:.+]] = llvm.call @sqrtf(%[[NEARBY]]) : (f32) -> f32
// CHECK: %[[EXP:.+]] = llvm.call @expf(%[[SQRT]]) : (f32) -> f32
// CHECK: %[[EXP2:.+]] = llvm.call @exp2f(%[[EXP]]) : (f32) -> f32
// CHECK: %[[LOG:.+]] = llvm.call @logf(%[[EXP2]]) : (f32) -> f32
// CHECK: %[[LOG2:.+]] = llvm.call @log2f(%[[LOG]]) : (f32) -> f32
// CHECK: %[[LOG10:.+]] = llvm.call @log10f(%[[LOG2]]) : (f32) -> f32
// CHECK: %[[SIN:.+]] = llvm.call @sinf(%[[LOG10]]) : (f32) -> f32
// CHECK: %[[COS:.+]] = llvm.call @cosf(%[[SIN]]) : (f32) -> f32
// CHECK: %[[TAN:.+]] = llvm.call @tanf(%[[COS]]) : (f32) -> f32
// CHECK: llvm.return %[[TAN]] : f32
// CHECK-LABEL: llvm.func @binary(
// CHECK-SAME: %[[A:[^:]+]]: f32, %[[B:[^:]+]]: f32)
// CHECK: %[[MAX:.+]] = llvm.call @fmaxf(%[[A]], %[[B]]) : (f32, f32) -> f32
// CHECK: %[[MIN:.+]] = llvm.call @fminf(%[[MAX]], %[[B]]) : (f32, f32) -> f32
// CHECK: %[[POW:.+]] = llvm.call @powf(%[[MIN]], %[[B]]) : (f32, f32) -> f32
// CHECK: %[[SIGN:.+]] = llvm.call @copysignf(%[[POW]], %[[A]]) : (f32, f32) -> f32
// CHECK: %[[FMA:.+]] = llvm.call @fmaf(%[[SIGN]], %[[A]], %[[B]]) : (f32, f32, f32) -> f32
// CHECK: llvm.return %[[FMA]] : f32
module {
  llvm.func @unary(%x: f32) -> f32 {
    %floor = llvm.intr.floor(%x) : (f32) -> f32
    %ceil = llvm.intr.ceil(%floor) : (f32) -> f32
    %trunc = llvm.intr.trunc(%ceil) : (f32) -> f32
    %round = llvm.intr.round(%trunc) : (f32) -> f32
    // Without a floating-point environment the rounding mode is always to
    // nearest, ties to even, and nearbyint, which differs from rint only in
    // not raising the inexact exception, is rint.
    %even = llvm.intr.roundeven(%round) : (f32) -> f32
    %rint = llvm.intr.rint(%even) : (f32) -> f32
    %nearby = llvm.intr.nearbyint(%rint) : (f32) -> f32
    %sqrt = llvm.intr.sqrt(%nearby) : (f32) -> f32
    %exp = llvm.intr.exp(%sqrt) : (f32) -> f32
    %exp2 = llvm.intr.exp2(%exp) : (f32) -> f32
    %log = llvm.intr.log(%exp2) : (f32) -> f32
    %log2 = llvm.intr.log2(%log) : (f32) -> f32
    %log10 = llvm.intr.log10(%log2) : (f32) -> f32
    %sin = llvm.intr.sin(%log10) : (f32) -> f32
    %cos = llvm.intr.cos(%sin) : (f32) -> f32
    %tan = llvm.intr.tan(%cos) : (f32) -> f32
    llvm.return %tan : f32
  }
  llvm.func @binary(%a: f32, %b: f32) -> f32 {
    %max = llvm.intr.maxnum(%a, %b) : (f32, f32) -> f32
    %min = llvm.intr.minnum(%max, %b) : (f32, f32) -> f32
    %pow = llvm.intr.pow(%min, %b) : (f32, f32) -> f32
    %sign = llvm.intr.copysign(%pow, %a) : (f32, f32) -> f32
    %fma = llvm.intr.fma(%sign, %a, %b) : (f32, f32, f32) -> f32
    llvm.return %fma : f32
  }
}

// -----

// An existing declaration or definition of the C function is reused, and
// fast-math flags are dropped: the library function is always exact C.

// CHECK-LABEL: module {
// CHECK-NOT: llvm.func @floorf(f32) -> f32
// CHECK: llvm.func @fmaxf(f32, f32) -> f32
// CHECK-NOT: llvm.func @fmaxf(
// CHECK-LABEL: llvm.func @floorf(
// CHECK-LABEL: llvm.func @user(
// CHECK: llvm.call @floorf(%{{.+}}) : (f32) -> f32
// CHECK: llvm.call @fmaxf(%{{.+}}, %{{.+}}) : (f32, f32) -> f32
// CHECK-NOT: fastmath
module {
  llvm.func @fmaxf(f32, f32) -> f32
  llvm.func @floorf(%x: f32) -> f32 {
    llvm.return %x : f32
  }
  llvm.func @user(%x: f32, %y: f32) -> f32 {
    %a = llvm.intr.floor(%x) {fastmathFlags = #llvm.fastmath<fast>} : (f32) -> f32
    %b = llvm.intr.maxnum(%a, %y) {fastmathFlags = #llvm.fastmath<nnan>} : (f32, f32) -> f32
    llvm.return %b : f32
  }
}

// -----

// llvm.intr.fabs is expanded natively, memcpy and memset are raised, and
// double and vector math has no Host representation: they stay.

// CHECK-LABEL: llvm.func @kept(
// CHECK: llvm.intr.fabs(%{{.+}}) : (f32) -> f32
// CHECK: llvm.intr.floor(%{{.+}}) : (f64) -> f64
// CHECK: llvm.intr.floor(%{{.+}}) : (vector<2xf32>) -> vector<2xf32>
// CHECK: llvm.intr.maximum(%{{.+}}, %{{.+}}) : (f32, f32) -> f32
// CHECK: "llvm.intr.memset"
// CHECK-NOT: llvm.func @floor
// CHECK-NOT: llvm.func @fabsf
module {
  llvm.func @kept(%x: f32, %d: f64, %v: vector<2xf32>, %p: !llvm.ptr) -> f32 {
    %a = llvm.intr.fabs(%x) : (f32) -> f32
    %b = llvm.intr.floor(%d) : (f64) -> f64
    %c = llvm.intr.floor(%v) : (vector<2xf32>) -> vector<2xf32>
    %m = llvm.intr.maximum(%a, %x) : (f32, f32) -> f32
    %zero = llvm.mlir.constant(0 : i8) : i8
    %size = llvm.mlir.constant(4 : i32) : i32
    "llvm.intr.memset"(%p, %zero, %size) <{isVolatile = false}> : (!llvm.ptr, i8, i32) -> ()
    llvm.return %m : f32
  }
}

// -----

// memmove has no native Udon lowering: it becomes a call of the C memmove,
// whose result (the destination) is unused. An i64 length is truncated to
// the 32-bit size_t of the Udon ABI. A volatile memmove stays.

// CHECK-LABEL: module {
// CHECK: llvm.func @memmove(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
// CHECK-LABEL: llvm.func @move(
// CHECK-SAME: %[[D:[^:]+]]: !llvm.ptr, %[[S:[^:]+]]: !llvm.ptr, %[[N:[^:]+]]: i32, %[[W:[^:]+]]: i64)
// CHECK: llvm.call @memmove(%[[D]], %[[S]], %[[N]]) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
// CHECK: %[[T:.+]] = llvm.trunc %[[W]] : i64 to i32
// CHECK: llvm.call @memmove(%[[D]], %[[S]], %[[T]]) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
// CHECK: "llvm.intr.memmove"(%[[D]], %[[S]], %[[N]]) <{isVolatile = true}>
module {
  llvm.func @move(%d: !llvm.ptr, %s: !llvm.ptr, %n: i32, %w: i64) {
    "llvm.intr.memmove"(%d, %s, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
    "llvm.intr.memmove"(%d, %s, %w) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    "llvm.intr.memmove"(%d, %s, %n) <{isVolatile = true}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
    llvm.return
  }
}

// -----

// Clang emits modff as llvm.modf, which returns the fraction and the
// integral part as a structure. It becomes a call of the C modff with a
// stack slot for the integral part, which is loaded after the call. Only a
// structure whose users extract its parts is rewritten.

// CHECK-LABEL: module {
// CHECK: llvm.func @modff(f32, !llvm.ptr) -> f32
// CHECK-LABEL: llvm.func @split(
// CHECK-SAME: %[[X:[^:]+]]: f32)
// CHECK-NEXT: %[[ONE:.+]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[SLOT:.+]] = llvm.alloca %[[ONE]] x f32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
// CHECK: %[[FRACTION:.+]] = llvm.call @modff(%[[X]], %[[SLOT]]) : (f32, !llvm.ptr) -> f32
// CHECK-NEXT: %[[INTEGRAL:.+]] = llvm.load %[[SLOT]] {alignment = 4 : i64} : !llvm.ptr -> f32
// CHECK-NOT: llvm.extractvalue
// CHECK: llvm.fadd %[[FRACTION]], %[[INTEGRAL]] : f32
// CHECK: llvm.call_intrinsic "llvm.modf.f32"
module {
  llvm.func @split(%x: f32) -> f32 {
    %zero = llvm.mlir.constant(0.0 : f32) : f32
    %y = llvm.fadd %x, %zero : f32
    %parts = llvm.call_intrinsic "llvm.modf.f32"(%x) : (f32) -> !llvm.struct<(f32, f32)>
    %fraction = llvm.extractvalue %parts[0] : !llvm.struct<(f32, f32)>
    %integral = llvm.extractvalue %parts[1] : !llvm.struct<(f32, f32)>
    %sum = llvm.fadd %fraction, %integral : f32
    llvm.return %sum : f32
  }
  llvm.func @escaping(%x: f32) -> !llvm.struct<(f32, f32)> {
    %parts = llvm.call_intrinsic "llvm.modf.f32"(%x) : (f32) -> !llvm.struct<(f32, f32)>
    llvm.return %parts : !llvm.struct<(f32, f32)>
  }
}
