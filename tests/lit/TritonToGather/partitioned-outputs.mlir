// REQUIRES: triton
// RUN: %vrc-opt %S/../../infrastructure/triton/dual_output.ttir --vrc-lower-triton-to-gather="buffer-sizes=16,16,16 program-grid=1,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=DUAL
// RUN: %vrc-opt %S/../../infrastructure/triton/in_place.ttir --vrc-lower-triton-to-gather="buffer-sizes=16 program-grid=1,1,1" --canonicalize --vrc-prove-synthesized-gather-kernels | %FileCheck %s --check-prefix=INPLACE
// RUN: %python -c "import pathlib; p=pathlib.Path(r'%S/../../infrastructure/triton/in_place.ttir'); print(p.read_text(encoding='utf-8').replace('%7 = tt.load %6', '%offset = tt.addptr %5, %2 : tensor<16x!tt.ptr<f32>>, tensor<16xi32>\n    %7 = tt.load %offset'))" > %t.shifted
// RUN: not %vrc-opt %t.shifted --vrc-lower-triton-to-gather="buffer-sizes=16 program-grid=1,1,1" 2>&1 | %FileCheck %s --check-prefix=SHIFTED

// DUAL: vrc.opencl_entry
// DUAL: vrc.gather_proven
// DUAL: memref.store
// DUAL: vrc.gather_proven
// DUAL: memref.store
// DUAL-NOT: vrc.gather_proven
// DUAL-NOT: memref.store

// INPLACE: vrc.gather_proven
// INPLACE-SAME: vrc.opencl_in_place
// INPLACE: memref.store
// SHIFTED: in-place Triton requires unmasked same-address loads
