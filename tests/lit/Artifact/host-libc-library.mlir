// DEFINE: %{inputs} = %S/Inputs/host-libc
// DEFINE: %{host_cc} = %clang -target spir-unknown-unknown -x c -std=c11 -nostdlibinc -I%S/../../../include -Xclang -fdefault-calling-conv=cdecl -O1 -fno-inline -fno-discard-value-names -fomit-frame-pointer -ffp-contract=off -emit-llvm
// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %{host_cc} -ffreestanding -fno-builtin -c %{inputs}/library.c -o %t/library.bc
// RUN: %vrccl --emit-host-link-library --host-llvm %t/library.bc -o %t/library.mlir
// RUN: %FileCheck %s --check-prefix=LIBRARY --implicit-check-not=llvm.intr.floor --implicit-check-not=spir_funccc < %t/library.mlir
// RUN: %vrccl --emit-host-link-library --host-llvm %t/library.bc -o %t/library.mlirbc
// RUN: %FileCheck %s --check-prefix=BYTECODE < %t/library.mlirbc
// RUN: %vrc-opt %t/library.mlirbc | %FileCheck %s --check-prefix=LIBRARY --implicit-check-not=llvm.intr.floor --implicit-check-not=spir_funccc
// RUN: %{host_cc} -c %{inputs}/library-host.c -o %t/library-host.bc
// RUN: %{host_cc} -S %{inputs}/library-host.c -o - | %FileCheck %s --check-prefix=MEMMOVE
// RUN: %vrccl --emit-linked-artifact --host-llvm %t/library-host.bc --host-link-library %t/library.mlirbc --host-link-library %{inputs}/libm-stubs.mlir -o %t/linked
// RUN: %vrccl --finalize-artifact %t/linked/artifact.mlir -o %t/finalized
// RUN: %vrccl --export-unity-artifact %t/finalized/artifact.mlir -o %t/bundle
// RUN: %FileCheck %s --check-prefix=BUNDLE --implicit-check-not=UnityEngineMathf.__Sqrt__ < %t/bundle/host.uasm
// RUN: %{host_cc} -ffreestanding -fno-builtin -c %{inputs}/exporting.c -o %t/exporting.bc
// RUN: not %vrccl --emit-host-link-library --host-llvm %t/exporting.bc -o %t/exporting.mlirbc 2>&1 | %FileCheck %s --check-prefix=EXPORT
// RUN: not %vrccl --emit-host-link-library -o %t/absent.mlirbc 2>&1 | %FileCheck %s --check-prefix=ABSENT

// A Host link library retains helper definitions and raised libc calls. A
// caller's memmove builtin is instead lowered to the VM's block copy extern.
// LIBRARY: llvm.func {{[a-z_ ]*}}@strlen(
// LIBRARY: llvm.call @floorf(
// BYTECODE: {{^ML[^[:print:]]R}}
// MEMMOVE: call void @llvm.memmove
// BUNDLE: EXTERN, "UnityEngineMathf.__Floor__SystemSingle__SystemSingle"
// BUNDLE: .export __{{[0-9]+}}_Shift{{$}}
// BUNDLE: EXTERN, "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_SystemInt32_SystemInt32__SystemVoid"
// BUNDLE: .export __{{[0-9]+}}_Measure{{$}}
// EXPORT: Host link library must not
// ABSENT: --emit-host-link-library requires --host-llvm
