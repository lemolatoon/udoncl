// RUN: %vrc-opt %s --udoncl-import-rms-norm-device-variant="reduce=%S/Inputs/rms-norm-reduce.mlir finalize=%S/Inputs/rms-norm-finalize.mlir" | %FileCheck %s
// RUN: %python -c "import pathlib; p=pathlib.Path(r'%S/Inputs/rms-norm-finalize.mlir'); print(p.read_text(encoding='utf-8').replace('partials: memref<1xf32>', 'partials: memref<2xf32>'))" > %t.abi
// RUN: not %vrc-opt %s --udoncl-import-rms-norm-device-variant="reduce=%S/Inputs/rms-norm-reduce.mlir finalize=%t.abi" 2>&1 | %FileCheck %s --check-prefix=ABI
// RUN: %python -c "import pathlib; p=pathlib.Path(r'%S/Inputs/rms-norm-finalize.mlir'); print(p.read_text(encoding='utf-8').replace('vrc.synthesized_kernel,', 'vrc.gather_proven, vrc.synthesized_kernel,'))" > %t.proven
// RUN: not %vrc-opt %s --udoncl-import-rms-norm-device-variant="reduce=%S/Inputs/rms-norm-reduce.mlir finalize=%t.proven" 2>&1 | %FileCheck %s --check-prefix=UNASSIGNED

module {}

// CHECK-DAG: @square_sum_device::@square_sum
// CHECK-DAG: @weighted_device::@weighted
// ABI: finalize ABI
// UNASSIGNED: unassigned full gather kernel
