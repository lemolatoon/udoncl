// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -DMNIST_CONV=1 -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-device.cl -o %t/device.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-bundle.json --device-llvm %t/device.ll -o %t/bundle
// RUN: %FileCheck %s --check-prefix=ABI1 < %t/bundle/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER1 < %t/bundle/kernels/kernel_20.hlsl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-math.cl -o %t/math.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-math-bundle.json --device-llvm %t/math.ll -o %t/math-bundle
// RUN: %FileCheck %s --check-prefix=ABI3 < %t/math-bundle/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER3 < %t/math-bundle/kernels/kernel_23.hlsl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-tile-2d.cl -o %t/tile-2d.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-tile-2d-bundle.json --device-llvm %t/tile-2d.ll -o %t/tile-2d-bundle
// RUN: %FileCheck %s --check-prefix=ABI5 < %t/tile-2d-bundle/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER5 < %t/tile-2d-bundle/kernels/kernel_24.hlsl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-multi-input.cl -o %t/multi-input.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-multi-input-bundle.json --device-llvm %t/multi-input.ll -o %t/multi-input-bundle
// RUN: %FileCheck %s --check-prefix=ABI7 < %t/multi-input-bundle/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER7 < %t/multi-input-bundle/kernels/kernel_25.hlsl
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-bad-input-words.json --device-llvm %t/multi-input.ll -o %t/bad-input-words 2>&1 | %FileCheck %s --check-prefix=REJECT8
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-subview.cl -o %t/subview.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-subview-bundle.json --device-llvm %t/subview.ll -o %t/subview-bundle
// RUN: %FileCheck %s --check-prefix=ABI10 < %t/subview-bundle/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER10 < %t/subview-bundle/kernels/kernel_26.hlsl
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-bad-subview-bounds.json --device-llvm %t/subview.ll -o %t/bad-subview-bounds 2>&1 | %FileCheck %s --check-prefix=REJECT11
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-guarded-index.cl -o %t/guarded-index.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-guarded-index-bundle.json --device-llvm %t/guarded-index.ll -o %t/guarded-index-bundle
// RUN: %FileCheck %s --check-prefix=ABI13 < %t/guarded-index-bundle/manifest.json
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-unguarded-index.cl -o %t/unguarded-index.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-unguarded-index-bundle.json --device-llvm %t/unguarded-index.ll -o %t/unguarded-index-bundle 2>&1 | %FileCheck %s --check-prefix=REJECT15
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-nested-guard.cl -o %t/nested-guard.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-nested-tightest-bundle.json --device-llvm %t/nested-guard.ll -o %t/nested-tightest-bundle
// RUN: %FileCheck %s --check-prefix=ABI17 < %t/nested-tightest-bundle/manifest.json
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-nested-zero-bound-bundle.json --device-llvm %t/nested-guard.ll -o %t/nested-zero-bound-bundle
// RUN: %FileCheck %s --check-prefix=ABI18 < %t/nested-zero-bound-bundle/manifest.json
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-nested-loose-bundle.json --device-llvm %t/nested-guard.ll -o %t/nested-loose-bundle 2>&1 | %FileCheck %s --check-prefix=REJECT19
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-packed.cl -o %t/packed.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-packed-bundle.json --device-llvm %t/packed.ll -o %t/packed-bundle
// RUN: %FileCheck %s --check-prefix=ABI21 < %t/packed-bundle/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER21 --implicit-check-not='asfloat(bytes' < %t/packed-bundle/kernels/kernel_27.hlsl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-two-outputs.cl -o %t/two-outputs.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-two-outputs-bundle.json --device-llvm %t/two-outputs.ll -o %t/two-outputs-bundle 2>&1 | %FileCheck %s --check-prefix=REJECT23
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-invalid-tile-2d.cl -o %t/invalid-tile-2d.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-invalid-tile-2d.json --device-llvm %t/invalid-tile-2d.ll -o %t/invalid-tile-2d 2>&1 | %FileCheck %s --check-prefix=REJECT25
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/Inputs/large-gather-bundles-large-2d.cl -o %t/large-2d.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-large-2d-bundle.json --device-llvm %t/large-2d.ll -o %t/large-2d-bundle
// RUN: %FileCheck %s --check-prefix=ABI27 < %t/large-2d-bundle/manifest.json
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/large-gather-bundles-too-large.json --device-llvm %t/device.ll -o %t/too-large 2>&1 | %FileCheck %s --check-prefix=REJECT28

// ABI1: "args": [
// ABI1: {
// ABI1: "access": "read"
// ABI1: "binding": "_VRC_Input"
// ABI1: "element_type": "float32"
// ABI1: "required_bytes": 43200
// ABI1: }
// ABI1: {
// ABI1: "access": "write"
// ABI1: "binding": "SV_Target"
// ABI1: "element_type": "float32"
// ABI1: "required_bytes": 43200
// ABI1: }
// ABI1: ],
// ABI1: "scalar_payload_bytes": 0
// ABI1: "global_size": [
// ABI1-NEXT: 10800,
// ABI1-NEXT: 1,
// ABI1-NEXT: 1
// ABI1-NEXT: ],
// ABI1: "id": 20,
// ABI1: "name": "mnist_conv",
// ABI1: "shader": "kernels/kernel_20.shader"
// ABI1: "target_texture": {
// ABI1: "height": 2,
// ABI1: "width": 8192
// SHADER1-DAG: uint(position.x)
// SHADER1-DAG:  - ((
// SHADER1-DAG:  /
// ABI3: "args": [
// ABI3: {
// ABI3: "access": "read"
// ABI3: "binding": "_VRC_Input"
// ABI3: "element_type": "float32"
// ABI3: "required_bytes": 64
// ABI3: }
// ABI3: {
// ABI3: "access": "write"
// ABI3: "binding": "SV_Target"
// ABI3: "element_type": "float32"
// ABI3: "required_bytes": 64
// ABI3: }
// ABI3: ],
// ABI3: "scalar_payload_bytes": 0
// ABI3: "global_size": [
// ABI3-NEXT: 16,
// ABI3-NEXT: 1,
// ABI3-NEXT: 1
// ABI3-NEXT: ],
// ABI3: "id": 23,
// ABI3: "name": "math_probe",
// ABI3: "shader": "kernels/kernel_23.shader"
// ABI3: "target_texture": {
// ABI3: "height": 1,
// ABI3: "width": 16
// SHADER3-DAG: cos(
// SHADER3-DAG: sin(
// SHADER3-DAG: exp(
// ABI5: "args": [
// ABI5: {
// ABI5: "access": "read"
// ABI5: "binding": "_VRC_Input"
// ABI5: "element_type": "float32"
// ABI5: "required_bytes": 128
// ABI5: }
// ABI5: {
// ABI5: "access": "write"
// ABI5: "binding": "SV_Target"
// ABI5: "element_type": "float32"
// ABI5: "required_bytes": 128
// ABI5: }
// ABI5: ],
// ABI5: "scalar_payload_bytes": 0
// ABI5: "global_size": [
// ABI5-NEXT: 8,
// ABI5-NEXT: 4,
// ABI5-NEXT: 1
// ABI5-NEXT: ],
// ABI5: "id": 24,
// ABI5: "name": "tile_2d",
// ABI5: "shader": "kernels/kernel_24.shader"
// ABI5: "target_texture": {
// ABI5: "height": 4,
// ABI5: "width": 8
// SHADER5-DAG: uint(position.x)
// SHADER5-DAG: uint(position.y)
// SHADER5-DAG: _VRC_Input.Load(int3(
// SHADER5-DAG:  - ((
// SHADER5-DAG:  /
// ABI7: "args": [
// ABI7: {
// ABI7: "access": "read"
// ABI7: "binding": "_VRC_Input"
// ABI7: "element_type": "float32"
// ABI7: "required_bytes": 128
// ABI7: }
// ABI7: {
// ABI7: "access": "read"
// ABI7: "binding": "_VRC_Input1"
// ABI7: "element_type": "float32"
// ABI7: "required_bytes": 256
// ABI7: }
// ABI7: {
// ABI7: "access": "write"
// ABI7: "binding": "SV_Target"
// ABI7: "element_type": "float32"
// ABI7: "required_bytes": 64
// ABI7: }
// ABI7: {
// ABI7: "binding": "_VRC_Arg3"
// ABI7: "scalar_payload_offset": 0
// ABI7: }
// ABI7: ],
// ABI7: "scalar_payload_bytes": 4
// ABI7: "global_size": [
// ABI7-NEXT: 16,
// ABI7-NEXT: 1,
// ABI7-NEXT: 1
// ABI7-NEXT: ],
// ABI7: "id": 25,
// ABI7: "name": "add_scaled",
// ABI7: "shader": "kernels/kernel_25.shader"
// ABI7: "target_texture": {
// ABI7: "height": 1,
// ABI7: "width": 16
// SHADER7-DAG: Texture2D<float4> _VRC_Input : register(t0);
// SHADER7-DAG: Texture2D<float4> _VRC_Input1 : register(t1);
// SHADER7-DAG: cbuffer Params : register(b13)
// SHADER7-DAG: _VRC_Input.Load
// SHADER7-DAG: _VRC_Input1.Load
// SHADER7-DAG: float _VRC_Arg3;
// REJECT8: gather proof: input_words must provide one positive capacity per input
// ABI10: "args": [
// ABI10: {
// ABI10: "access": "read"
// ABI10: "binding": "_VRC_Input"
// ABI10: "element_type": "float32"
// ABI10: "required_bytes": 256
// ABI10: }
// ABI10: {
// ABI10: "access": "write"
// ABI10: "binding": "SV_Target"
// ABI10: "element_type": "float32"
// ABI10: "required_bytes": 64
// ABI10: }
// ABI10: {
// ABI10: "binding": "_VRC_Arg2"
// ABI10: "maximum": 16
// ABI10: "minimum": 8
// ABI10: "scalar_payload_offset": 0
// ABI10: }
// ABI10: ],
// ABI10: "scalar_payload_bytes": 4
// ABI10: "global_size": [
// ABI10-NEXT: 16,
// ABI10-NEXT: 1,
// ABI10-NEXT: 1
// ABI10-NEXT: ],
// ABI10: "id": 26,
// ABI10: "name": "subview",
// ABI10: "shader": "kernels/kernel_26.shader"
// ABI10: "target_texture": {
// ABI10: "height": 1,
// ABI10: "width": 16
// SHADER10-DAG: 64u;
// REJECT11: gather proof: buffer index bounds are not proven within the declared extent for argument 0: inferred [8, 75] but capacity is 64
// ABI13: "args": [
// ABI13: {
// ABI13: "access": "read"
// ABI13: "binding": "_VRC_Input"
// ABI13: "element_type": "float32"
// ABI13: "required_bytes": 256
// ABI13: }
// ABI13: {
// ABI13: "access": "read"
// ABI13: "binding": "_VRC_Input1"
// ABI13: "element_type": "uint32"
// ABI13: "required_bytes": 64
// ABI13: }
// ABI13: {
// ABI13: "access": "write"
// ABI13: "binding": "SV_Target"
// ABI13: "element_type": "float32"
// ABI13: "required_bytes": 64
// ABI13: }
// ABI13: {
// ABI13: "binding": "_VRC_Arg3"
// ABI13: "maximum": 0
// ABI13: "minimum": 0
// ABI13: "scalar_payload_offset": 0
// ABI13: }
// ABI13: {
// ABI13: "binding": "_VRC_Arg4"
// ABI13: "maximum": 64
// ABI13: "minimum": 1
// ABI13: "scalar_payload_offset": 4
// ABI13: }
// ABI13: ],
// ABI13: "scalar_payload_bytes": 8
// ABI13: "global_size": [
// ABI13-NEXT: 16,
// ABI13-NEXT: 1,
// ABI13-NEXT: 1
// ABI13-NEXT: ],
// ABI13: "id": 27,
// ABI13: "name": "guarded_index",
// ABI13: "shader": "kernels/kernel_27.shader"
// ABI13: "target_texture": {
// ABI13: "height": 1,
// ABI13: "width": 16
// REJECT15: gather proof: buffer index bounds are not proven within the declared extent for argument 0
// ABI17: "args": [
// ABI17: {
// ABI17: "access": "read"
// ABI17: "binding": "_VRC_Input"
// ABI17: "element_type": "float32"
// ABI17: "required_bytes": 32
// ABI17: }
// ABI17: {
// ABI17: "access": "write"
// ABI17: "binding": "SV_Target"
// ABI17: "element_type": "float32"
// ABI17: "required_bytes": 64
// ABI17: }
// ABI17: {
// ABI17: "binding": "_VRC_Arg2"
// ABI17: "maximum": 16
// ABI17: "minimum": 1
// ABI17: "scalar_payload_offset": 0
// ABI17: }
// ABI17: {
// ABI17: "binding": "_VRC_Arg3"
// ABI17: "maximum": 8
// ABI17: "minimum": 1
// ABI17: "scalar_payload_offset": 4
// ABI17: }
// ABI17: ],
// ABI17: "scalar_payload_bytes": 8
// ABI17: "global_size": [
// ABI17-NEXT: 16,
// ABI17-NEXT: 1,
// ABI17-NEXT: 1
// ABI17-NEXT: ],
// ABI17: "id": 29,
// ABI17: "name": "nested_guard",
// ABI17: "shader": "kernels/kernel_29.shader"
// ABI17: "target_texture": {
// ABI17: "height": 1,
// ABI17: "width": 16
// ABI18: "args": [
// ABI18: {
// ABI18: "access": "read"
// ABI18: "binding": "_VRC_Input"
// ABI18: "element_type": "float32"
// ABI18: "required_bytes": 32
// ABI18: }
// ABI18: {
// ABI18: "access": "write"
// ABI18: "binding": "SV_Target"
// ABI18: "element_type": "float32"
// ABI18: "required_bytes": 64
// ABI18: }
// ABI18: {
// ABI18: "binding": "_VRC_Arg2"
// ABI18: "maximum": 16
// ABI18: "minimum": 1
// ABI18: "scalar_payload_offset": 0
// ABI18: }
// ABI18: {
// ABI18: "binding": "_VRC_Arg3"
// ABI18: "maximum": 8
// ABI18: "minimum": 0
// ABI18: "scalar_payload_offset": 4
// ABI18: }
// ABI18: ],
// ABI18: "scalar_payload_bytes": 8
// ABI18: "global_size": [
// ABI18-NEXT: 16,
// ABI18-NEXT: 1,
// ABI18-NEXT: 1
// ABI18-NEXT: ],
// ABI18: "id": 29,
// ABI18: "name": "nested_guard",
// ABI18: "shader": "kernels/kernel_29.shader"
// ABI18: "target_texture": {
// ABI18: "height": 1,
// ABI18: "width": 16
// REJECT19: gather proof: buffer index bounds are not proven within the declared extent for argument 0: inferred [0, 8] but capacity is 8
// ABI21: "args": [
// ABI21: {
// ABI21: "access": "read"
// ABI21: "binding": "_VRC_Input"
// ABI21: "element_type": "uint32"
// ABI21: "required_bytes": 256
// ABI21: }
// ABI21: {
// ABI21: "access": "write"
// ABI21: "binding": "SV_Target"
// ABI21: "element_type": "float32"
// ABI21: "required_bytes": 64
// ABI21: }
// ABI21: {
// ABI21: "binding": "_VRC_Arg2"
// ABI21: "maximum": 16
// ABI21: "minimum": 8
// ABI21: "scalar_payload_offset": 0
// ABI21: }
// ABI21: ],
// ABI21: "scalar_payload_bytes": 4
// ABI21: "global_size": [
// ABI21-NEXT: 16,
// ABI21-NEXT: 1,
// ABI21-NEXT: 1
// ABI21-NEXT: ],
// ABI21: "id": 27,
// ABI21: "name": "packed",
// ABI21: "shader": "kernels/kernel_27.shader"
// ABI21: "target_texture": {
// ABI21: "height": 1,
// ABI21: "width": 16
// SHADER21-DAG:  = bytes
// SHADER21-DAG:  = float(
// REJECT23: gather proof: requires one or more metadata-proven const 32-bit inputs and exactly one trailing 32-bit output before scalar arguments
// REJECT25: gather proof: requires exactly one complete output[global_id] store
// ABI27: "args": [
// ABI27: {
// ABI27: "access": "read"
// ABI27: "binding": "_VRC_Input"
// ABI27: "element_type": "float32"
// ABI27: "required_bytes": 131072
// ABI27: }
// ABI27: {
// ABI27: "access": "write"
// ABI27: "binding": "SV_Target"
// ABI27: "element_type": "float32"
// ABI27: "required_bytes": 131072
// ABI27: }
// ABI27: ],
// ABI27: "scalar_payload_bytes": 0
// ABI27: "global_size": [
// ABI27-NEXT: 8192,
// ABI27-NEXT: 4,
// ABI27-NEXT: 1
// ABI27-NEXT: ],
// ABI27: "id": 25,
// ABI27: "name": "large_2d",
// ABI27: "shader": "kernels/kernel_25.shader"
// ABI27: "target_texture": {
// ABI27: "height": 4,
// ABI27: "width": 8192
// REJECT28: C boundary recovery: unsupported config version or launch profile
