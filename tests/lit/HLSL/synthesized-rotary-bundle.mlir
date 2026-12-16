// RUN: rm -rf %t
// RUN: %python %S/Inputs/synthesized-rotary-inputs.py %S/../../infrastructure/fixtures/synthesized_rotary.mlir %t
// RUN: %vrccl --emit-native-device-bundle %t/ok.json --device-mlir %S/../../infrastructure/fixtures/synthesized_rotary.mlir -o %t/ok
// RUN: %FileCheck %s --check-prefix=ABI < %t/ok/manifest.json
// RUN: %FileCheck %s --check-prefix=PROOF < %t/ok/frontend.recovered.mlir
// RUN: %FileCheck %s --check-prefix=SHADER --implicit-check-not="mad(" --implicit-check-not="fma(" < %t/ok/kernels/kernel_300.hlsl
// RUN: not %vrccl --emit-native-device-bundle %t/grid.json --device-mlir %S/../../infrastructure/fixtures/synthesized_rotary.mlir -o %t/grid 2>&1 | %FileCheck %s --check-prefix=GRID
// RUN: not %vrccl --emit-native-device-bundle %t/pitch.json --device-mlir %S/../../infrastructure/fixtures/synthesized_rotary.mlir -o %t/pitch 2>&1 | %FileCheck %s --check-prefix=PITCH
// RUN: not %vrccl --emit-native-device-bundle %t/bounds.json --device-mlir %S/../../infrastructure/fixtures/synthesized_rotary.mlir -o %t/bounds 2>&1 | %FileCheck %s --check-prefix=BOUNDS
// RUN: not %vrccl --emit-native-device-bundle %t/name.json --device-mlir %S/../../infrastructure/fixtures/synthesized_rotary.mlir -o %t/name 2>&1 | %FileCheck %s --check-prefix=NAME
// RUN: not %vrccl --emit-native-device-bundle %t/forged.json --device-mlir %t/forged.mlir -o %t/forged 2>&1 | %FileCheck %s --check-prefix=FORGED

// ABI: "artifact_stage": "native-device-prototype"
// ABI: "args": [
// ABI-COUNT-5: "kind":
// ABI-NOT: "kind":
// ABI: ],
// ABI-NEXT: "cost":
// ABI: "scalar_payload_bytes": 4
// ABI: "global_size": [
// ABI-NEXT: 8192,
// ABI-NEXT: 16,
// ABI-NEXT: 1
// ABI: "id": 300
// ABI: "name": "synthesized_rotary"
// PROOF: gpu.func @synthesized_rotary
// PROOF-SAME: vrc.gather_proven
// PROOF-SAME: vrc.synthesized_kernel
// SHADER: precise float
// GRID: global_size does not match
// PITCH: input_words does not match
// BOUNDS: argument_bounds
// NAME: no gpu.func @missing
// FORGED: inferred [0, 256] but capacity is 256
