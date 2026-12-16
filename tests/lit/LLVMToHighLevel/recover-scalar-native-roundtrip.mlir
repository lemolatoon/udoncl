// The original LLVM and its recovered roundtrip satisfy the same C oracle.
// RUN: %vrc-translate --import-llvm %S/Inputs/loop.ll | %vrc-opt --vrc-recover-high-level --verify-each | %mlir-opt --convert-scf-to-cf --convert-arith-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts --verify-each | %mlir-translate --mlir-to-llvmir > %t.loop.ll
// RUN: %vrc-translate --import-llvm %S/Inputs/scalar-ops.ll | %vrc-opt --vrc-recover-high-level --verify-each | %mlir-opt --convert-scf-to-cf --convert-arith-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts --verify-each | %mlir-translate --mlir-to-llvmir > %t.scalar-ops.ll
// RUN: %vrc-translate --import-llvm %S/Inputs/stack.ll | %vrc-opt --vrc-recover-high-level --verify-each | %mlir-opt --convert-scf-to-cf --convert-arith-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts --verify-each | %mlir-translate --mlir-to-llvmir > %t.stack.ll
// RUN: %clang %S/Inputs/recover-scalar-native-roundtrip.c %S/Inputs/loop.ll %S/Inputs/scalar-ops.ll %S/Inputs/stack.ll -o %t.original.exe
// RUN: %t.original.exe
// RUN: %clang %S/Inputs/recover-scalar-native-roundtrip.c %t.loop.ll %t.scalar-ops.ll %t.stack.ll -o %t.recovered.exe
// RUN: %t.recovered.exe
