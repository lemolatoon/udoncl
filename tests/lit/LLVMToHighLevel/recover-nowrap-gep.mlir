// RUN: %vrc-translate --import-llvm %S/Inputs/nowrap-gep.ll | %vrc-opt --vrc-raise-llvm-memory | %FileCheck %s --implicit-check-not=llvm.getelementptr

// CHECK-DAG: memref.store
// CHECK-DAG: memref.load
