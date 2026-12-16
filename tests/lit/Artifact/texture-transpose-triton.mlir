// REQUIRES: triton
// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %vrc-opt %S/../../infrastructure/triton/layout_transpose.ttir --vrc-lower-triton-to-gather="buffer-sizes=2048,2048 program-grid=64,1,1" --canonicalize -o %t/triton.mlir
// RUN: %python %S/Inputs/texture-transpose-input.py triton %S/Inputs/texture-transpose.mlir %t/graph.mlir %t/triton.mlir
// RUN: %vrccl --emit-linked-artifact --host-mlir %t/graph.mlir --device-texel-format=rgba32_float -o %t/linked
// RUN: %FileCheck %s --check-prefix=LAYOUT < %t/linked/artifact.mlir
// RUN: %vrccl --finalize-artifact %t/linked/artifact.mlir -o %t/finalized
// RUN: %vrccl --export-unity-artifact %t/finalized/artifact.mlir -o %t/bundle
// RUN: %FileCheck %s --check-prefix=DIRECT < %t/bundle/kernels/kernel_4097.hlsl
// RUN: %FileCheck %s --check-prefix=DIRECT < %t/bundle/kernels/kernel_4098.hlsl

// Use one physical layout when a TTIR kernel and a synthesized kernel read
// the same private buffer, including signed index expressions from TTIR.
// LAYOUT-COUNT-3: vrc.texture_transpose = #vrcgpu.texture_transpose<32, 64>
// LAYOUT-NOT: vrc.texture_transpose
// DIRECT-NOT: {{[^[:alnum:]_](32|64)u[^[:alnum:]_]}}
// DIRECT: _VRC_Input.Load
// DIRECT-NOT: {{[^[:alnum:]_](32|64)u[^[:alnum:]_]}}
