// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/../../../libraries/udondnn/device/large_pointwise.cl -o %t/0-large-pointwise.ll
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-synthesized-dispatch-bundle.mlir --device-llvm %t/0-large-pointwise.ll -o %t/1-linked
// RUN: %vrccl --finalize-artifact %t/1-linked/artifact.mlir -o %t/2-finalized
// RUN: %vrccl --export-unity-artifact %t/2-finalized/artifact.mlir -o %t/3-bundle
// RUN: %FileCheck %s --check-prefix=ABI3 < %t/3-bundle/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER < %t/3-bundle/kernels/kernel_4096.shader
// RUN: %FileCheck %s --check-prefix=LOADS < %t/3-bundle/kernels/kernel_4096.hlsl
// RUN: %FileCheck %s --check-prefix=DISPATCH --implicit-check-not=gpu.module --implicit-check-not=vrc.synthesized --implicit-check-not=__vrc_opencl_dispatch_rotary < %t/3-bundle/host.async-runtime.mlir
// RUN: %FileCheck %s --check-prefix=MATERIALS --implicit-check-not=__udoncl_kernel_material_ --implicit-check-not=__vrc_opencl_dispatch_rotary < %t/3-bundle/host.uasm
// RUN: not %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-synthesized-dispatch-mismatch.mlir --device-llvm %t/0-large-pointwise.ll -o %t/4-linked 2>&1 | %FileCheck %s --check-prefix=REJECT4
// RUN: not %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-synthesized-dispatch-unproven.mlir --device-llvm %t/0-large-pointwise.ll -o %t/5-linked 2>&1 | %FileCheck %s --check-prefix=REJECT5
// RUN: not %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-synthesized-dispatch-dangling.mlir --device-llvm %t/0-large-pointwise.ll -o %t/6-linked 2>&1 | %FileCheck %s --check-prefix=REJECT6
// RUN: not %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-synthesized-dispatch-small.mlir -o %t/7-linked 2>&1 | %FileCheck %s --check-prefix=REJECT7
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-synthesized-dispatch-uncalled.mlir --device-llvm %t/0-large-pointwise.ll -o %t/8-linked
// RUN: %vrccl --finalize-artifact %t/8-linked/artifact.mlir -o %t/9-finalized
// RUN: %vrccl --export-unity-artifact %t/9-finalized/artifact.mlir -o %t/10-uncalled
// RUN: %FileCheck %s --check-prefix=ABI10 < %t/10-uncalled/manifest.json
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-synthesized-dispatch-alone.mlir -o %t/11-linked
// RUN: %vrccl --finalize-artifact %t/11-linked/artifact.mlir -o %t/12-finalized
// RUN: %vrccl --export-unity-artifact %t/12-finalized/artifact.mlir -o %t/13-alone
// RUN: %FileCheck %s --check-prefix=ABI13 < %t/13-alone/manifest.json
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-synthesized-dispatch-alone.mlir --device-work-budget=device_cost=1 -o %t/14-linked > %t/14-linked.stdout 2> %t/14-linked.stderr
// RUN: %FileCheck %s --check-prefix=BUDGET < %t/14-linked.stderr
// RUN: %vrccl --finalize-artifact %t/14-linked/artifact.mlir -o %t/15-finalized
// RUN: %vrccl --export-unity-artifact %t/15-finalized/artifact.mlir -o %t/16-rotary-partition-fallback
// RUN: %FileCheck %s --check-prefix=ABI16 < %t/16-rotary-partition-fallback/manifest.json
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/../../infrastructure/fixtures/device-partition-broadcast.mlir --device-texel-format=rgba32_float -o %t/17-linked
// RUN: %vrccl --finalize-artifact %t/17-linked/artifact.mlir -o %t/18-finalized
// RUN: %vrccl --export-unity-artifact %t/18-finalized/artifact.mlir -o %t/19-broadcast-original
// RUN: %FileCheck %s --check-prefix=ABI19 < %t/19-broadcast-original/manifest.json
// RUN: %FileCheck %s --check-prefix=DRAW19 < %t/19-broadcast-original/host.uasm
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/../../infrastructure/fixtures/device-partition-broadcast.mlir --device-texel-format=rgba32_float --device-work-budget=device_cost=606000 -o %t/20-linked
// RUN: %vrccl --finalize-artifact %t/20-linked/artifact.mlir -o %t/21-finalized
// RUN: %vrccl --export-unity-artifact %t/21-finalized/artifact.mlir -o %t/22-broadcast-partitioned
// RUN: %FileCheck %s --check-prefix=ABI22 < %t/22-broadcast-partitioned/manifest.json
// RUN: %FileCheck %s --check-prefix=DRAW22 < %t/22-broadcast-partitioned/host.uasm
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-synthesized-dispatch-compact-layout-chain-rgba8_unorm.mlir --device-llvm %t/0-large-pointwise.ll --device-texel-format=rgba8_unorm -o %t/23-linked
// RUN: %vrccl --finalize-artifact %t/23-linked/artifact.mlir -o %t/24-finalized
// RUN: %vrccl --export-unity-artifact %t/24-finalized/artifact.mlir -o %t/25-compact-layout-chain-rgba8_unorm
// RUN: %FileCheck %s --check-prefix=ABI25 < %t/25-compact-layout-chain-rgba8_unorm/manifest.json
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-synthesized-dispatch-compact-layout-chain-rgba8_unorm.mlir --device-llvm %t/0-large-pointwise.ll --device-texel-format=rgba32_float -o %t/26-linked
// RUN: %vrccl --finalize-artifact %t/26-linked/artifact.mlir -o %t/27-finalized
// RUN: %vrccl --export-unity-artifact %t/27-finalized/artifact.mlir -o %t/28-compact-layout-chain-rgba32_float
// RUN: %FileCheck %s --check-prefix=ABI28 < %t/28-compact-layout-chain-rgba32_float/manifest.json
// RUN: cat %t/19-broadcast-original/manifest.json %t/22-broadcast-partitioned/manifest.json | %FileCheck %s --check-prefix=PUBLIC

// ABI3: "global_size": [
// ABI3-NEXT: 8192,
// ABI3-NEXT: 16,
// ABI3-NEXT: 1
// ABI3-NEXT: ],
// ABI3: "id": 234,
// ABI3: "name": "udondnn_large_op_tensor",
// ABI3: "shader": "kernels/kernel_234.shader",
// ABI3: "global_size": [
// ABI3-NEXT: 8192,
// ABI3-NEXT: 16,
// ABI3-NEXT: 1
// ABI3-NEXT: ],
// ABI3: "id": 4096,
// ABI3: "name": "synthesized_rotary",
// ABI3: "shader": "kernels/kernel_4096.shader",
// ABI3-NOT: "shader": "kernels/kernel_
// ABI3: "dispatch_sites": [
// ABI3: "function": "rotate"
// ABI3: "kernel_id": 234
// ABI3: "resources": 4
// ABI3: "function": "rotate"
// ABI3: "kernel_id": 4096
// ABI3: "resources": 4
// SHADER: _VRC_Input ("Input 0", 2D)
// SHADER-NEXT: _VRC_Input1 ("Input 1", 2D)
// SHADER-NEXT: _VRC_Input2 ("Input 2", 2D)
// SHADER-NEXT: _VRC_Arg4 ("Arg4", Integer)
// SHADER-NOT: _VRC_Input3
// SHADER-NOT: _VRC_Arg3
// LOADS-COUNT-4: .Load(
// LOADS-NOT: .Load(
// DISPATCH: = vrc.dispatch %
// DISPATCH-SAME: kernel_id = 234 : i32
// DISPATCH-NOT: vrc.fragment_cost
// DISPATCH: = vrc.dispatch %
// DISPATCH-SAME: kernel_id = 4096 : i32
// DISPATCH-SAME: resource_accesses = ["read", "read", "read", "write"]
// DISPATCH-SAME: vrc.fragment_cost = {active = [{index = 4 : i64, max = 256 : i64}], loads = 4 : i64}
// DISPATCH-NOT: = vrc.dispatch %
// MATERIALS: .export __udoncl_dispatch_material_0
// MATERIALS: .export __udoncl_dispatch_material_1
// MATERIALS: PUSH, __udoncl_dispatch_material_1
// MATERIALS-COUNT-3: __SetTexture__SystemString_UnityEngineTexture__
// MATERIALS: __SetInteger__SystemString_SystemInt32__
// MATERIALS: VRCSDKBaseVRCGraphics.__Blit__
// REJECT4: vrc.synthesized_dispatch declaration does not match kernel @synthesized_rotary: argument 4 must be 'i32' but is 'f32'
// REJECT5: synthesized gather kernel: load index for argument 0 is not proven in bounds: inferred [0, 256] but capacity is 256
// REJECT6: vrc.synthesized_dispatch @synthesized::@gone does not name a synthesized kernel
// REJECT7: synthesized kernel @synthesized_rotary writes 131072 words but the Unity buffers are 8192x8 textures
// ABI10: "global_size": [
// ABI10-NEXT: 8192,
// ABI10-NEXT: 16,
// ABI10-NEXT: 1
// ABI10-NEXT: ],
// ABI10: "id": 234,
// ABI10: "name": "udondnn_large_op_tensor",
// ABI10: "shader": "kernels/kernel_234.shader",
// ABI10-NOT: "shader": "kernels/kernel_
// ABI10: "dispatch_sites": [
// ABI10: "function": "rotate"
// ABI10: "kernel_id": 234
// ABI10: "resources": 4
// ABI13: "global_size": [
// ABI13-NEXT: 8192,
// ABI13-NEXT: 16,
// ABI13-NEXT: 1
// ABI13-NEXT: ],
// ABI13: "id": 4096,
// ABI13: "name": "synthesized_rotary",
// ABI13: "shader": "kernels/kernel_4096.shader",
// ABI13-NOT: "shader": "kernels/kernel_
// ABI13: "dispatch_sites": [
// ABI13: "function": "rotate"
// ABI13: "kernel_id": 4096
// ABI13: "resources": 4
// BUDGET: {{.*}}cannot partition{{.*}}kernel 4096 (synthesized_rotary){{.*}}budget 1;{{.*}}original dispatch retained
// BUDGET-NOT: cannot partition
// ABI16: "global_size": [
// ABI16-NEXT: 8192,
// ABI16-NEXT: 16,
// ABI16-NEXT: 1
// ABI16-NEXT: ],
// ABI16: "id": 4096,
// ABI16: "name": "synthesized_rotary",
// ABI16: "shader": "kernels/kernel_4096.shader",
// ABI16-NOT: "shader": "kernels/kernel_
// ABI16: "dispatch_sites": [
// ABI16: "function": "rotate"
// ABI16: "kernel_id": 4096
// ABI16: "resources": 4
// ABI19: "global_size": [
// ABI19-NEXT: 8192,
// ABI19-NEXT: 4,
// ABI19-NEXT: 1
// ABI19-NEXT: ],
// ABI19: "id": 4096,
// ABI19: "name": "broadcast",
// ABI19: "shader": "kernels/kernel_4096.shader",
// ABI19-NOT: "shader": "kernels/kernel_
// ABI19: "dispatch_sites": [
// ABI19: "function": "run"
// ABI19: "kernel_id": 4096
// ABI19: "resources": 4
// DRAW19-COUNT-1: VRCSDKBaseVRCGraphics.__Blit__
// DRAW19-NOT: VRCSDKBaseVRCGraphics.__Blit__
// ABI22: "buffers": [
// ABI22: {
// ABI22: "capacity_bytes": 65536
// ABI22: "format": "rgba32_float"
// ABI22: "height": 2
// ABI22: "id": 5
// ABI22: "width": 2048
// ABI22: }
// ABI22: {
// ABI22: "capacity_bytes": 65536
// ABI22: "format": "rgba32_float"
// ABI22: "height": 2
// ABI22: "id": 6
// ABI22: "width": 2048
// ABI22: }
// ABI22: "global_size": [
// ABI22-NEXT: 8192,
// ABI22-NEXT: 4,
// ABI22-NEXT: 1
// ABI22-NEXT: ],
// ABI22: "id": 4096,
// ABI22: "name": "broadcast",
// ABI22: "shader": "kernels/kernel_4096.shader",
// ABI22: "global_size": [
// ABI22-NEXT: 8192,
// ABI22-NEXT: 2,
// ABI22-NEXT: 1
// ABI22-NEXT: ],
// ABI22: "id": 4097,
// ABI22: "name": "broadcast_tile_0",
// ABI22: "shader": "kernels/kernel_4097.shader",
// ABI22: "global_size": [
// ABI22-NEXT: 8192,
// ABI22-NEXT: 2,
// ABI22-NEXT: 1
// ABI22-NEXT: ],
// ABI22: "id": 4098,
// ABI22: "name": "broadcast_tile_1",
// ABI22: "shader": "kernels/kernel_4098.shader",
// ABI22: "global_size": [
// ABI22-NEXT: 8192,
// ABI22-NEXT: 4,
// ABI22-NEXT: 1
// ABI22-NEXT: ],
// ABI22: "id": 4099,
// ABI22: "name": "broadcast_merge",
// ABI22: "shader": "kernels/kernel_4099.shader",
// ABI22-NOT: "shader": "kernels/kernel_
// ABI22: "dispatch_sites": [
// ABI22: "function": "run"
// ABI22: "kernel_id": 4097
// ABI22: "resources": 4
// ABI22: "function": "run"
// ABI22: "kernel_id": 4098
// ABI22: "resources": 4
// ABI22: "function": "run"
// ABI22: "kernel_id": 4099
// ABI22: "resources": 3
// DRAW22-COUNT-3: VRCSDKBaseVRCGraphics.__Blit__
// DRAW22-NOT: VRCSDKBaseVRCGraphics.__Blit__
// ABI25: "buffers": [
// ABI25: {
// ABI25: "capacity_bytes": 36
// ABI25: "format": "rgba8_unorm"
// ABI25: "height": 1
// ABI25: "id": 8
// ABI25: "width": 9
// ABI25: }
// ABI25: {
// ABI25: "capacity_bytes": 32
// ABI25: "format": "rgba8_unorm"
// ABI25: "height": 1
// ABI25: "id": 9
// ABI25: "width": 10
// ABI25: }
// ABI25: {
// ABI25: "capacity_bytes": 40
// ABI25: "format": "rgba8_unorm"
// ABI25: "height": 1
// ABI25: "id": 10
// ABI25: "width": 10
// ABI25: }
// ABI25: "global_size": [
// ABI25-NEXT: 8192,
// ABI25-NEXT: 16,
// ABI25-NEXT: 1
// ABI25-NEXT: ],
// ABI25: "id": 234,
// ABI25: "name": "udondnn_large_op_tensor",
// ABI25: "shader": "kernels/kernel_234.shader",
// ABI25: "global_size": [
// ABI25-NEXT: 8192,
// ABI25-NEXT: 16,
// ABI25-NEXT: 1
// ABI25-NEXT: ],
// ABI25: "id": 4096,
// ABI25: "name": "synthesized_rotary",
// ABI25: "shader": "kernels/kernel_4096.shader",
// ABI25: "global_size": [
// ABI25-NEXT: 4,
// ABI25-NEXT: 2,
// ABI25-NEXT: 1
// ABI25-NEXT: ],
// ABI25: "id": 4097,
// ABI25: "name": "produce",
// ABI25: "shader": "kernels/kernel_4097.shader",
// ABI25: "target_texture": {
// ABI25: "width": 10
// ABI25: "global_size": [
// ABI25-NEXT: 8,
// ABI25-NEXT: 1,
// ABI25-NEXT: 1
// ABI25-NEXT: ],
// ABI25: "id": 4098,
// ABI25: "name": "consume",
// ABI25: "shader": "kernels/kernel_4098.shader",
// ABI25: "target_texture": {
// ABI25: "width": 10
// ABI25-NOT: "shader": "kernels/kernel_
// ABI25: "dispatch_sites": [
// ABI25: "function": "rotate"
// ABI25: "kernel_id": 234
// ABI25: "resources": 4
// ABI25: "function": "rotate"
// ABI25: "kernel_id": 4096
// ABI25: "resources": 4
// ABI25: "function": "run"
// ABI25: "kernel_id": 4097
// ABI25: "resources": 2
// ABI25: "function": "run"
// ABI25: "kernel_id": 4098
// ABI25: "resources": 2
// ABI25: "function": "run"
// ABI25: "kernel_id": 4097
// ABI25: "resources": 2
// ABI28: "buffers": [
// ABI28: {
// ABI28: "capacity_bytes": 36
// ABI28: "format": "rgba32_float"
// ABI28: "height": 1
// ABI28: "id": 8
// ABI28: "width": 3
// ABI28: }
// ABI28: {
// ABI28: "capacity_bytes": 32
// ABI28: "format": "rgba32_float"
// ABI28: "height": 1
// ABI28: "id": 9
// ABI28: "width": 3
// ABI28: }
// ABI28: {
// ABI28: "capacity_bytes": 40
// ABI28: "format": "rgba32_float"
// ABI28: "height": 1
// ABI28: "id": 10
// ABI28: "width": 3
// ABI28: }
// ABI28: "global_size": [
// ABI28-NEXT: 8192,
// ABI28-NEXT: 16,
// ABI28-NEXT: 1
// ABI28-NEXT: ],
// ABI28: "id": 234,
// ABI28: "name": "udondnn_large_op_tensor",
// ABI28: "shader": "kernels/kernel_234.shader",
// ABI28: "global_size": [
// ABI28-NEXT: 8192,
// ABI28-NEXT: 16,
// ABI28-NEXT: 1
// ABI28-NEXT: ],
// ABI28: "id": 4096,
// ABI28: "name": "synthesized_rotary",
// ABI28: "shader": "kernels/kernel_4096.shader",
// ABI28: "global_size": [
// ABI28-NEXT: 4,
// ABI28-NEXT: 2,
// ABI28-NEXT: 1
// ABI28-NEXT: ],
// ABI28: "id": 4097,
// ABI28: "name": "produce",
// ABI28: "shader": "kernels/kernel_4097.shader",
// ABI28: "target_texture": {
// ABI28: "width": 3
// ABI28: "global_size": [
// ABI28-NEXT: 8,
// ABI28-NEXT: 1,
// ABI28-NEXT: 1
// ABI28-NEXT: ],
// ABI28: "id": 4098,
// ABI28: "name": "consume",
// ABI28: "shader": "kernels/kernel_4098.shader",
// ABI28: "target_texture": {
// ABI28: "width": 3
// ABI28-NOT: "shader": "kernels/kernel_
// ABI28: "dispatch_sites": [
// ABI28: "function": "rotate"
// ABI28: "kernel_id": 234
// ABI28: "resources": 4
// ABI28: "function": "rotate"
// ABI28: "kernel_id": 4096
// ABI28: "resources": 4
// ABI28: "function": "run"
// ABI28: "kernel_id": 4097
// ABI28: "resources": 2
// ABI28: "function": "run"
// ABI28: "kernel_id": 4098
// ABI28: "resources": 2
// ABI28: "function": "run"
// ABI28: "kernel_id": 4097
// ABI28: "resources": 2
// PUBLIC: "public_abi_fingerprint": "[[PUBLIC:[0-9a-f]+]]"
// PUBLIC: "public_abi_fingerprint": "[[PUBLIC]]"
