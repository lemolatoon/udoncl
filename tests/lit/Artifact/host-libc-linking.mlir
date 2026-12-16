// DEFINE: %{inputs} = %S/Inputs/host-libc
// DEFINE: %{host_cc} = %clang -target spir-unknown-unknown -x c -std=c11 -nostdlibinc -I%S/../../../include -Xclang -fdefault-calling-conv=cdecl -O1 -fno-inline -fno-discard-value-names -fomit-frame-pointer -ffp-contract=off -emit-llvm
// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %{host_cc} -c %{inputs}/strlen.c -o %t/strlen.bc
// RUN: %vrccl --emit-linked-artifact --host-llvm %t/strlen.bc -o %t/strlen
// RUN: %vrccl --finalize-artifact %t/strlen/artifact.mlir -o %t/strlen-final
// RUN: %vrccl --export-unity-artifact %t/strlen-final/artifact.mlir -o %t/strlen-bundle
// RUN: %FileCheck %s --check-prefix=MEASURE < %t/strlen-bundle/host.uasm

// RUN: %{host_cc} -c %{inputs}/sqrtf.c -o %t/sqrtf.bc
// RUN: %vrccl --emit-linked-artifact --host-llvm %t/sqrtf.bc --host-link-library %{inputs}/libm-stubs.mlir -o %t/sqrtf
// RUN: %vrccl --finalize-artifact %t/sqrtf/artifact.mlir -o %t/sqrtf-final
// RUN: %vrccl --export-unity-artifact %t/sqrtf-final/artifact.mlir -o %t/sqrtf-bundle
// RUN: %FileCheck %s --check-prefix=SQRT --implicit-check-not=UnityEngineMathf.__Floor__ < %t/sqrtf-bundle/host.uasm
// RUN: not %vrccl --emit-linked-artifact --host-llvm %t/sqrtf.bc -o %t/unlinked 2>&1 | %FileCheck %s --check-prefix=UNLINKED
// RUN: not %vrccl --emit-linked-artifact --host-llvm %t/sqrtf.bc --host-link-library %t/absent.mlir -o %t/missing 2>&1 | %FileCheck %s --check-prefix=MISSING

// RUN: %{host_cc} -c %{inputs}/hypot.c -o %t/hypot.bc
// RUN: %vrccl --emit-linked-artifact --host-llvm %t/hypot.bc --host-link-library %{inputs}/libm-floor.mlir --host-link-library %{inputs}/libm-stubs.mlir -o %t/hypot
// RUN: %vrccl --finalize-artifact %t/hypot/artifact.mlir -o %t/hypot-final
// RUN: %vrccl --export-unity-artifact %t/hypot-final/artifact.mlir -o %t/hypot-bundle
// RUN: %FileCheck %s --check-prefixes=SQRT,FLOOR < %t/hypot-bundle/host.uasm

// RUN: %{host_cc} -c %{inputs}/floorf.c -o %t/floorf.bc
// RUN: %{host_cc} -S %{inputs}/floorf.c -o - | %FileCheck %s --check-prefix=INTRINSICS
// RUN: %vrccl --emit-linked-artifact --host-llvm %t/floorf.bc --host-link-library %{inputs}/libm-stubs.mlir -o %t/floorf
// RUN: %vrccl --finalize-artifact %t/floorf/artifact.mlir -o %t/floorf-final
// RUN: %vrccl --export-unity-artifact %t/floorf-final/artifact.mlir -o %t/floorf-bundle
// RUN: %FileCheck %s --check-prefixes=FLOOR,MAX --implicit-check-not=UnityEngineMathf.__Sqrt__ < %t/floorf-bundle/host.uasm
// RUN: not %vrccl --emit-linked-artifact --host-llvm %t/floorf.bc -o %t/floor-missing 2>&1 | %FileCheck %s --check-prefix=FLOOR-MISSING

// RUN: %vrccl --emit-linked-artifact --host-mlir %{inputs}/with-host-mlir.mlir --host-llvm %t/sqrtf.bc --host-link-library %{inputs}/libm-stubs.mlir -o %t/both
// RUN: %vrccl --finalize-artifact %t/both/artifact.mlir -o %t/both-final
// RUN: %vrccl --export-unity-artifact %t/both-final/artifact.mlir -o %t/both-bundle
// RUN: %FileCheck %s --check-prefixes=ANSWER,SQRT < %t/both-bundle/host.uasm
// RUN: not %vrccl --emit-linked-artifact --host-mlir %{inputs}/with-host-mlir.mlir --host-link-library %{inputs}/libm-stubs.mlir -o %t/mlir-only 2>&1 | %FileCheck %s --check-prefix=MLIR-ONLY

// The program may supply a libc definition; otherwise the Host linker selects
// only reached functions from its libraries for both ordinary and intrinsic calls.
// MEASURE: .export __{{[0-9]+}}_Measure{{$}}
// ANSWER: .export Answer{{$}}
// SQRT: EXTERN, "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"
// FLOOR: EXTERN, "UnityEngineMathf.__Floor__SystemSingle__SystemSingle"
// MAX: EXTERN, "UnityEngineMathf.__Max__SystemSingle_SystemSingle__SystemSingle"
// INTRINSICS: call {{.*}} @llvm.floor.f32(
// INTRINSICS: call {{.*}} @llvm.maxnum.f32(
// UNLINKED: Unity library helper requires a definition: sqrtf
// MISSING: cannot load host library
// FLOOR-MISSING: Unity library helper requires a definition: {{floorf|fmaxf}}
// MLIR-ONLY: --host-link-library requires --host-llvm
