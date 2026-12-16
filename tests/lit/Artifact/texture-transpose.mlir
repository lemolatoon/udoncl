// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %python %S/Inputs/texture-transpose-input.py mixed %S/Inputs/texture-transpose.mlir %t/mixed.mlir
// RUN: %python %S/Inputs/texture-transpose-input.py odd %S/Inputs/texture-transpose.mlir %t/odd.mlir
// RUN: %python %S/Inputs/texture-transpose-input.py transfer %S/Inputs/texture-transpose.mlir %t/transfer.mlir

// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/texture-transpose.mlir --device-texel-format=rgba8_unorm -o %t/closed8
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/texture-transpose.mlir --device-texel-format=rgba32_float -o %t/closed32
// RUN: %FileCheck %s --check-prefix=LAYOUT < %t/closed8/artifact.mlir
// RUN: %FileCheck %s --check-prefix=LAYOUT < %t/closed32/artifact.mlir
// RUN: %vrccl --finalize-artifact %t/closed8/artifact.mlir -o %t/final8
// RUN: %vrccl --finalize-artifact %t/closed32/artifact.mlir -o %t/final32
// RUN: %vrccl --export-unity-artifact %t/final8/artifact.mlir -o %t/bundle8
// RUN: %vrccl --export-unity-artifact %t/final32/artifact.mlir -o %t/bundle32
// RUN: %FileCheck %s --check-prefix=DIRECT < %t/bundle8/kernels/kernel_4097.hlsl
// RUN: %FileCheck %s --check-prefix=DIRECT < %t/bundle8/kernels/kernel_4098.hlsl
// RUN: %FileCheck %s --check-prefix=DIRECT < %t/bundle32/kernels/kernel_4097.hlsl
// RUN: %FileCheck %s --check-prefix=DIRECT < %t/bundle32/kernels/kernel_4098.hlsl

// RUN: %vrccl --emit-linked-artifact --host-mlir %t/mixed.mlir --device-texel-format=rgba8_unorm -o %t/mixed8
// RUN: %vrccl --emit-linked-artifact --host-mlir %t/mixed.mlir --device-texel-format=rgba32_float -o %t/mixed32
// RUN: %vrccl --emit-linked-artifact --host-mlir %t/transfer.mlir -o %t/transfer
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/texture-transpose.mlir --capture-dispatch-sites=0 -o %t/unproven
// RUN: %FileCheck %s --check-prefix=LINEAR < %t/mixed8/artifact.mlir
// RUN: %FileCheck %s --check-prefix=LINEAR < %t/mixed32/artifact.mlir
// RUN: %FileCheck %s --check-prefix=LINEAR < %t/transfer/artifact.mlir
// RUN: %FileCheck %s --check-prefix=LINEAR < %t/unproven/artifact.mlir
// RUN: %vrccl --finalize-artifact %t/mixed8/artifact.mlir -o %t/mixed-final8
// RUN: %vrccl --finalize-artifact %t/mixed32/artifact.mlir -o %t/mixed-final32
// RUN: %vrccl --export-unity-artifact %t/mixed-final8/artifact.mlir -o %t/mixed-bundle8
// RUN: %vrccl --export-unity-artifact %t/mixed-final32/artifact.mlir -o %t/mixed-bundle32
// RUN: cat %t/bundle8/manifest.json %t/mixed-bundle8/manifest.json | %FileCheck %s --check-prefix=FINGERPRINT
// RUN: cat %t/bundle32/manifest.json %t/mixed-bundle32/manifest.json | %FileCheck %s --check-prefix=FINGERPRINT
// RUN: %FileCheck %s --check-prefixes=BUFFERS,RGBA8 < %t/bundle8/manifest.json
// RUN: %FileCheck %s --check-prefixes=BUFFERS,RGBA8 < %t/mixed-bundle8/manifest.json
// RUN: %FileCheck %s --check-prefixes=BUFFERS,RGBA32 < %t/bundle32/manifest.json
// RUN: %FileCheck %s --check-prefixes=BUFFERS,RGBA32 < %t/mixed-bundle32/manifest.json

// RUN: %vrccl --emit-linked-artifact --host-mlir %t/odd.mlir --device-texel-format=rgba32_float -o %t/odd
// RUN: %FileCheck %s --check-prefix=ODD < %t/odd/artifact.mlir
// RUN: %vrccl --finalize-artifact %t/odd/artifact.mlir -o %t/odd-final
// RUN: %vrccl --export-unity-artifact %t/odd-final/artifact.mlir -o %t/odd-bundle
// RUN: %FileCheck %s --check-prefix=ODD-DIRECT < %t/odd-bundle/kernels/kernel_4097.hlsl
// RUN: %FileCheck %s --check-prefix=ODD-DIRECT < %t/odd-bundle/kernels/kernel_4098.hlsl

// Both consumers must agree with the producer on the physical permutation.
// A linear consumer, Host transfer, or unknown dispatch keeps the whole graph linear.
// LAYOUT-COUNT-3: vrc.texture_transpose = #vrcgpu.texture_transpose<32, 64>
// LAYOUT-NOT: vrc.texture_transpose
// LINEAR-NOT: vrc.texture_transpose
// LINEAR: artifact.package
// LINEAR-NOT: vrc.texture_transpose
// ODD-COUNT-3: vrc.texture_transpose = #vrcgpu.texture_transpose<31, 67>
// ODD-NOT: vrc.texture_transpose

// The transpose arithmetic disappeared from the generated consumers.
// DIRECT-NOT: {{[^[:alnum:]_](32|64)u[^[:alnum:]_]}}
// DIRECT: _VRC_Input.Load
// DIRECT-NOT: {{[^[:alnum:]_](32|64)u[^[:alnum:]_]}}
// ODD-DIRECT-NOT: {{[^[:alnum:]_](31|67)u[^[:alnum:]_]}}
// ODD-DIRECT: _VRC_Input.Load
// ODD-DIRECT-NOT: {{[^[:alnum:]_](31|67)u[^[:alnum:]_]}}

// FINGERPRINT: "public_abi_fingerprint": "[[HASH:[a-f0-9]+]]"
// FINGERPRINT: "public_abi_fingerprint": "[[HASH]]"

// For either graph, preserve resource geometry and the chosen encoding.
// BUFFERS: "buffers": [
// BUFFERS: "capacity_bytes": 4,
// RGBA8: "format": "rgba8_unorm"
// RGBA32: "format": "rgba32_float"
// BUFFERS: "height": 1,
// BUFFERS-NEXT: "id": 1,
// BUFFERS: "width": 1
// BUFFERS: "capacity_bytes": 8192,
// BUFFERS: "height": 1,
// BUFFERS-NEXT: "id": 2,
// RGBA8: "width": 2048
// RGBA32: "width": 512
// BUFFERS: "capacity_bytes": 8192,
// BUFFERS: "height": 1,
// BUFFERS-NEXT: "id": 3,
// RGBA8: "width": 2048
// RGBA32: "width": 512
// BUFFERS: "capacity_bytes": 8192,
// BUFFERS: "height": 1,
// BUFFERS-NEXT: "id": 4,
// RGBA8: "width": 2048
// RGBA32: "width": 512
// BUFFERS-NEXT: }
// BUFFERS-NEXT: ],
// BUFFERS: "program": {
// RGBA8-NOT: "texel_format"
// RGBA32: "texel_format": "rgba32_float"
// BUFFERS: "public_abi_fingerprint"
