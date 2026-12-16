// REQUIRES: triton
// RUN: %vrc-opt %S/../../infrastructure/triton/vector_add.ttir | %FileCheck %s --check-prefix=PARSE
// RUN: %vrc-opt %S/../../infrastructure/triton/vector_add.ttir --vrc-lower-triton-to-gather="buffer-sizes=259,259,259 program-grid=2,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels | %FileCheck %s --implicit-check-not=tt. --check-prefix=TAIL
// RUN: %vrc-opt %S/../../infrastructure/triton/vector_add.ttir --vrc-lower-triton-to-gather="buffer-sizes=512,512,512 program-grid=2,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels | %FileCheck %s --implicit-check-not=tt. --check-prefix=FULL
// RUN: not %vrc-opt %S/../../infrastructure/triton/vector_add.ttir --vrc-lower-triton-to-gather="buffer-sizes=259,259,259 program-grid=1,1,1" 2>&1 | %FileCheck %s --check-prefix=GRID
// RUN: %python -c "import pathlib; p=pathlib.Path(r'%S/../../infrastructure/triton/vector_add.ttir'); print(p.read_text(encoding='utf-8').replace('tt.addptr %13, %4', 'tt.addptr %13, %2'))" > %t.bad-store
// RUN: not %vrc-opt %t.bad-store --vrc-lower-triton-to-gather="buffer-sizes=259,259,259 program-grid=2,1,1" 2>&1 | %FileCheck %s --check-prefix=STORE
// RUN: %vrc-opt %S/../../native/triton/lfm2_argmax.ttir --vrc-lower-triton-to-gather="buffer-sizes=65536,1 program-grid=1,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels | %FileCheck %s --implicit-check-not=tt. --check-prefix=ARGMAX
// RUN: %vrc-opt %S/../../infrastructure/triton/layout_transpose.ttir --vrc-lower-triton-to-gather="buffer-sizes=2048,2048 program-grid=64,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels | %FileCheck %s --implicit-check-not=tt. --check-prefix=TRANSPOSE
// RUN: %python -c "import pathlib; p=pathlib.Path(r'%S/../../infrastructure/triton/layout_transpose.ttir'); print(p.read_text(encoding='utf-8').replace('dense<32> :', 'dense<0> :'))" > %t.zero
// RUN: %python -c "import pathlib; p=pathlib.Path(r'%S/../../infrastructure/triton/layout_transpose.ttir'); print(p.read_text(encoding='utf-8').replace('dense<32> :', 'dense<-32> :'))" > %t.negative
// RUN: %python -c "import pathlib; p=pathlib.Path(r'%S/../../infrastructure/triton/layout_transpose.ttir'); print(p.read_text(encoding='utf-8').replace('%5 = arith.remsi %4,', '%negative = arith.subi %2, %4 : tensor<32xi32>\n    %5 = arith.remsi %negative,'))" > %t.sub
// RUN: %python -c "import pathlib; p=pathlib.Path(r'%S/../../infrastructure/triton/layout_transpose.ttir'); print(p.read_text(encoding='utf-8').replace('%5 = arith.remsi %4,', '%limit = arith.constant dense<2147483647> : tensor<32xi32>\n    %wrapped = arith.addi %4, %limit : tensor<32xi32>\n    %5 = arith.remsi %wrapped,'))" > %t.overflow
// RUN: not %vrc-opt %t.zero --vrc-lower-triton-to-gather="buffer-sizes=2048,2048 program-grid=64,1,1" 2>&1 | %FileCheck %s --check-prefix=DIVISOR
// RUN: not %vrc-opt %t.negative --vrc-lower-triton-to-gather="buffer-sizes=2048,2048 program-grid=64,1,1" 2>&1 | %FileCheck %s --check-prefix=DIVISOR
// RUN: not %vrc-opt %t.sub --vrc-lower-triton-to-gather="buffer-sizes=2048,2048 program-grid=64,1,1" 2>&1 | %FileCheck %s --check-prefix=DIVISOR
// RUN: not %vrc-opt %t.overflow --vrc-lower-triton-to-gather="buffer-sizes=2048,2048 program-grid=64,1,1" 2>&1 | %FileCheck %s --check-prefix=DIVISOR

// PARSE: tt.func public @add_kernel
// TAIL: gpu.func @add_kernel
// TAIL-SAME: memref<259xf32>
// TAIL-SAME: known_grid_size = array<i32: 259, 1, 1>
// TAIL-SAME: vrc.gather_proven
// TAIL: scf.if
// TAIL: arith.addf
// FULL: gpu.func @add_kernel
// FULL-SAME: memref<512xf32>
// FULL-SAME: known_grid_size = array<i32: 512, 1, 1>
// FULL-SAME: vrc.gather_proven
// FULL: scf.if
// FULL: arith.addf
// GRID: program-grid
// STORE: contiguous or reversed output
// ARGMAX: gpu.func @lfm2_argmax_triton
// ARGMAX-SAME: memref<65536xf32>
// ARGMAX-SAME: memref<1xi32>
// ARGMAX-SAME: vrc.gather_proven
// ARGMAX: scf.while
// ARGMAX: arith.cmpf ogt
// ARGMAX: memref.store
// TRANSPOSE: vrc.gather_proven
// TRANSPOSE-DAG: arith.divui
// TRANSPOSE-DAG: arith.remui
// TRANSPOSE: memref.load
// DIVISOR: requires a nonnegative logical index and positive constant divisor
