// RUN: %vrc-translate --import-llvm %S/Inputs/array-loop.ll > %t.loop
// RUN: %vrc-opt --vrc-raise-llvm-memory --verify-each %t.loop | %vrc-opt --verify-each | %FileCheck %s --check-prefix=MEMORY --implicit-check-not=llvm.alloca --implicit-check-not=llvm.getelementptr --implicit-check-not=llvm.load --implicit-check-not=llvm.store --implicit-check-not=builtin.unrealized_conversion_cast
// RUN: %vrc-opt --vrc-recover-high-level --verify-each %t.loop | %vrc-opt --verify-each | %FileCheck %s --check-prefix=LOOP
// RUN: %vrc-translate --import-llvm %S/Inputs/array-aliases.ll > %t.aliases
// RUN: %vrc-opt --vrc-raise-llvm-memory --verify-each %t.aliases | %vrc-opt --verify-each | %FileCheck %s --check-prefix=MEMORY --implicit-check-not=llvm.alloca --implicit-check-not=llvm.getelementptr --implicit-check-not=llvm.load --implicit-check-not=llvm.store --implicit-check-not=builtin.unrealized_conversion_cast
// RUN: %vrc-opt --vrc-raise-llvm-memory %t.aliases | %FileCheck %s --check-prefix=ALIASES
// RUN: %vrc-opt --vrc-recover-high-level --verify-each %t.aliases | %vrc-opt --verify-each | %FileCheck %s --check-prefix=HIGH
// RUN: %vrc-translate --import-llvm %S/Inputs/array-loop-32.ll | %vrc-opt --vrc-recover-high-level | %FileCheck %s --check-prefix=LOOP
// RUN: %vrc-translate --import-llvm %S/Inputs/array-loop-narrow-index.ll | %vrc-opt --vrc-recover-high-level | %FileCheck %s --check-prefix=LOOP
// RUN: %vrc-translate --import-llvm %S/Inputs/array-loop-aggregate-alignment.ll | %vrc-opt --vrc-recover-high-level | %FileCheck %s --check-prefix=LOOP

// MEMORY-DAG: llvm.func
// MEMORY-DAG: memref.alloca
// MEMORY-DAG: memref.store
// MEMORY-DAG: memref.load
// LOOP-DAG: memref<8xi32>
// LOOP-DAG: scf.while
// LOOP-DAG: memref.load
// LOOP-DAG: func.func
// ALIASES-DAG: memref<4xi32>
// ALIASES-DAG: memref<2xi16>
// ALIASES-DAG: memref<6xf32>
// ALIASES-DAG: alignment = 16
// ALIASES-DAG: alignment = 8
// ALIASES-DAG: alignment = 2
// HIGH: func.func
// HIGH: memref.load
