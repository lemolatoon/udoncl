// The original LLVM and its recovered roundtrip satisfy the same C oracle.
// RUN: %vrc-translate --import-llvm %S/Inputs/array-loop.ll | %vrc-opt --vrc-recover-high-level --verify-each | %mlir-opt --convert-scf-to-cf --expand-strided-metadata --finalize-memref-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts --verify-each | %mlir-translate --mlir-to-llvmir > %t.array-loop.ll
// RUN: %vrc-translate --import-llvm %S/Inputs/array-aliases.ll | %vrc-opt --vrc-recover-high-level --verify-each | %mlir-opt --convert-scf-to-cf --expand-strided-metadata --finalize-memref-to-llvm --convert-arith-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts --verify-each | %mlir-translate --mlir-to-llvmir > %t.array-aliases.ll
// RUN: %clang %S/Inputs/recover-array-native-roundtrip.c %S/Inputs/array-loop.ll %S/Inputs/array-aliases.ll -o %t.original.exe
// RUN: %t.original.exe
// RUN: %clang %S/Inputs/recover-array-native-roundtrip.c %t.array-loop.ll %t.array-aliases.ll -o %t.recovered.exe
// RUN: %t.recovered.exe
