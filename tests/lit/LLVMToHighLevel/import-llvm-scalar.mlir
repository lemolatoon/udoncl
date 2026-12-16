// RUN: %vrc-translate --import-llvm %S/Inputs/scalar.ll | %vrc-opt --verify-each | %FileCheck %s
// RUN: not %vrc-translate --import-llvm %S/Inputs/missing.ll 2>&1 | %FileCheck %s --check-prefix=MISSING
// RUN: %vrc-translate --import-llvm %S/Inputs/scalar.ll --metadata-output "%t frontend metadata.json" -o "%t module.mlir" > %t.stdout
// RUN: %FileCheck %s < "%t module.mlir"
// RUN: %FileCheck %s --check-prefix=METADATA < "%t frontend metadata.json"
// RUN: %FileCheck %s --allow-empty --check-prefix=EMPTY < %t.stdout
// RUN: not %vrc-translate --import-llvm %S/Inputs/scalar.ll --metadata-output "%t.missing/sidecar.json" > %t.rejected.stdout 2> %t.rejected.stderr
// RUN: %FileCheck %s --allow-empty --check-prefix=EMPTY < %t.rejected.stdout
// RUN: %FileCheck %s --check-prefix=WRITE-ERROR < %t.rejected.stderr

// CHECK-LABEL: llvm.func @add
// CHECK: llvm.add
// CHECK: llvm.return
// MISSING: missing.ll
// METADATA: "schema_version": 1
// EMPTY-NOT: {{.}}
// WRITE-ERROR: {{[Nn]}}o such file or directory
