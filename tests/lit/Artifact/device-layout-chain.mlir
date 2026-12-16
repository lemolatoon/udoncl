// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/device-layout-chain-device_layout_chain.mlir -o %t/0-linked
// RUN: %vrccl --finalize-artifact %t/0-linked/artifact.mlir -o %t/1-finalized
// RUN: %vrccl --export-unity-artifact %t/1-finalized/artifact.mlir -o %t/2-bundle
// RUN: %FileCheck %s --check-prefix=ABI2 < %t/2-bundle/manifest.json
// RUN: %FileCheck %s --check-prefix=PITCH < %t/2-bundle/kernels/kernel_4096.hlsl
// RUN: %FileCheck %s --check-prefix=PITCH < %t/2-bundle/kernels/kernel_4097.hlsl
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/device-layout-chain-oversized.mlir --device-texel-format=rgba32_float -o %t/3-linked
// RUN: %vrccl --finalize-artifact %t/3-linked/artifact.mlir -o %t/4-finalized
// RUN: %vrccl --export-unity-artifact %t/4-finalized/artifact.mlir -o %t/5-oversized
// RUN: %FileCheck %s --check-prefix=ABI5 < %t/5-oversized/manifest.json
// RUN: %FileCheck %s --check-prefix=OVERSIZED < %t/5-oversized/kernels/kernel_4096.hlsl
// RUN: not %vrccl --emit-linked-artifact --host-mlir %S/Inputs/device-layout-chain-split-texel.mlir --device-texel-format=rgba32_float -o %t/6-linked 2>&1 | %FileCheck %s --check-prefix=REJECT6
// RUN: not %vrccl --emit-linked-artifact --host-mlir %S/Inputs/device-layout-chain-conflicting.mlir -o %t/7-linked 2>&1 | %FileCheck %s --check-prefix=REJECT7
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/device-layout-chain-single-row-pitches.mlir --device-texel-format=rgba32_float -o %t/8-linked
// RUN: %vrccl --finalize-artifact %t/8-linked/artifact.mlir -o %t/9-finalized
// RUN: %vrccl --export-unity-artifact %t/9-finalized/artifact.mlir -o %t/10-single-row-pitches
// RUN: %FileCheck %s --check-prefix=ABI10 < %t/10-single-row-pitches/manifest.json

// ABI2: "buffers": [
// ABI2: {
// ABI2: "capacity_bytes": 32
// ABI2: "format": "rgba8_unorm"
// ABI2: "height": 1
// ABI2: "id": 1
// ABI2: "width": 8
// ABI2: }
// ABI2: {
// ABI2: "capacity_bytes": 32
// ABI2: "format": "rgba8_unorm"
// ABI2: "height": 1
// ABI2: "id": 2
// ABI2: "width": 8
// ABI2: }
// ABI2: {
// ABI2: "capacity_bytes": 32
// ABI2: "format": "rgba8_unorm"
// ABI2: "height": 1
// ABI2: "id": 3
// ABI2: "width": 8
// ABI2: }
// ABI2: "global_size": [
// ABI2-NEXT: 4,
// ABI2-NEXT: 2,
// ABI2-NEXT: 1
// ABI2-NEXT: ],
// ABI2: "id": 4096,
// ABI2: "name": "produce",
// ABI2: "shader": "kernels/kernel_4096.shader",
// ABI2: "global_size": [
// ABI2-NEXT: 8,
// ABI2-NEXT: 1,
// ABI2-NEXT: 1
// ABI2-NEXT: ],
// ABI2: "id": 4097,
// ABI2: "name": "consume",
// ABI2: "shader": "kernels/kernel_4097.shader",
// ABI2-NOT: "shader": "kernels/kernel_
// PITCH: uint [[PITCH:v[0-9]+]] = 8u;{{[[:space:]]+}}uint [[ROW:v[0-9]+]] = ({{v[0-9]+}} / [[PITCH]]);
// PITCH: _VRC_Input.Load(int3(int({{v[0-9]+}}), int([[ROW]])
// ABI5: "buffers": [
// ABI5: {
// ABI5: "capacity_bytes": 32
// ABI5: "format": "rgba32_float"
// ABI5: "height": 1
// ABI5: "id": 1
// ABI5: "width": 2
// ABI5: }
// ABI5: {
// ABI5: "capacity_bytes": 64
// ABI5: "format": "rgba32_float"
// ABI5: "height": 1
// ABI5: "id": 2
// ABI5: "width": 4
// ABI5: }
// ABI5: {
// ABI5: "capacity_bytes": 32
// ABI5: "format": "rgba32_float"
// ABI5: "height": 1
// ABI5: "id": 3
// ABI5: "width": 2
// ABI5: }
// ABI5: "global_size": [
// ABI5-NEXT: 4,
// ABI5-NEXT: 2,
// ABI5-NEXT: 1
// ABI5-NEXT: ],
// ABI5: "id": 4096,
// ABI5: "name": "produce",
// ABI5: "shader": "kernels/kernel_4096.shader",
// ABI5: "global_size": [
// ABI5-NEXT: 8,
// ABI5-NEXT: 1,
// ABI5-NEXT: 1
// ABI5-NEXT: ],
// ABI5: "id": 4097,
// ABI5: "name": "consume",
// ABI5: "shader": "kernels/kernel_4097.shader",
// ABI5-NOT: "shader": "kernels/kernel_
// OVERSIZED: discard;
// REJECT6: kernel output ends inside a texel shared by other words of the assigned buffer
// REJECT7: dispatches bind incompatible physical texture pitches for buffer argument 1: 16 and 8 in produce
// ABI10: "buffers": [
// ABI10: {
// ABI10: "capacity_bytes": 32
// ABI10: "format": "rgba32_float"
// ABI10: "height": 1
// ABI10: "id": 2
// ABI10: "width": 2
// ABI10: }
// ABI10: {
// ABI10: "capacity_bytes": 32
// ABI10: "format": "rgba32_float"
// ABI10: "height": 1
// ABI10: "id": 3
// ABI10: "width": 2
// ABI10: }
// ABI10: "global_size": [
// ABI10-NEXT: 4,
// ABI10-NEXT: 2,
// ABI10-NEXT: 1
// ABI10-NEXT: ],
// ABI10: "id": 4096,
// ABI10: "name": "produce",
// ABI10: "shader": "kernels/kernel_4096.shader",
// ABI10-NOT: "shader": "kernels/kernel_
