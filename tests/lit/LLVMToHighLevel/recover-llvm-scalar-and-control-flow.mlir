// RUN: %vrc-translate --import-llvm %S/Inputs/loop.ll > %t.loop
// RUN: %vrc-opt --vrc-raise-llvm-to-scalar --verify-each %t.loop | %FileCheck %s --check-prefix=SCALAR --implicit-check-not='{{^ +llvm.func +@}}' --implicit-check-not='llvm.add '
// RUN: %vrc-opt --vrc-recover-high-level --verify-each %t.loop | %vrc-opt --verify-each | %FileCheck %s --check-prefix=LOOP --implicit-check-not='cf.br ' --implicit-check-not='cf.cond_br '
// RUN: %vrc-translate --import-llvm %S/Inputs/scalar-ops.ll > %t.ops
// RUN: %vrc-opt --vrc-raise-llvm-to-scalar --verify-each %t.ops | %FileCheck %s --check-prefix=SCALAR --implicit-check-not='{{^ +llvm.func +@}}' --implicit-check-not='llvm.add '
// RUN: %vrc-opt --vrc-recover-high-level --verify-each %t.ops | %vrc-opt --verify-each | %FileCheck %s --check-prefix=OPS
// RUN: %vrc-translate --import-llvm %S/Inputs/stack.ll | %vrc-opt --vrc-recover-high-level --verify-each | %vrc-opt --verify-each | %FileCheck %s --check-prefix=STACK --implicit-check-not=llvm.alloca --implicit-check-not=llvm.load

// SCALAR: func.func
// SCALAR: arith.
// LOOP-DAG: scf.while
// LOOP-DAG: scf.if
// LOOP-DAG: overflow<nsw>
// OPS-DAG: overflow<nsw, nuw>
// OPS-DAG: arith.cmpi ult
// OPS-DAG: arith.extui
// OPS-DAG: arith.mulf
// OPS-DAG: arith.negf
// OPS-DAG: arith.divui
// OPS-DAG: arith.remui
// OPS-DAG: arith.divsi
// OPS-DAG: arith.remsi
// STACK: arith.addi
