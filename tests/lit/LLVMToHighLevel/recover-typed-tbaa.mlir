// RUN: %vrc-translate --import-llvm %S/Inputs/typed-tbaa.ll | %vrc-opt --vrc-raise-llvm-memory | %FileCheck %s --implicit-check-not=tbaa --implicit-check-not=llvm.getelementptr --implicit-check-not=llvm.load --implicit-check-not=llvm.store

// CHECK-DAG: memref<4xi32>
// CHECK-DAG: memref.store
// CHECK-DAG: memref.load
