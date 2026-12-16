// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/../../../libraries/udonblas/device/arena_sgemm.cl -o %t/arena_sgemm.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/arena-sgemm-variants-bundle-large.json --device-llvm %t/arena_sgemm.ll -o %t/large
// RUN: %FileCheck %s --check-prefix=ABI1 < %t/large/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER1COUNT1 < %t/large/kernels/kernel_249.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER1COUNT2 < %t/large/kernels/kernel_249.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER1COUNT3 < %t/large/kernels/kernel_249.hlsl
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/arena-sgemm-variants-bundle-wide.json --device-llvm %t/arena_sgemm.ll -o %t/wide
// RUN: %FileCheck %s --check-prefix=ABI2 < %t/wide/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER2COUNT1 < %t/wide/kernels/kernel_252.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER2COUNT2 < %t/wide/kernels/kernel_252.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER2COUNT3 < %t/wide/kernels/kernel_252.hlsl
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/arena-sgemm-variants-bundle-deep.json --device-llvm %t/arena_sgemm.ll -o %t/deep
// RUN: %FileCheck %s --check-prefix=ABI3 < %t/deep/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER3COUNT1 < %t/deep/kernels/kernel_253.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER3COUNT2 < %t/deep/kernels/kernel_253.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER3COUNT3 < %t/deep/kernels/kernel_253.hlsl
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/arena-sgemm-variants-bundle-short-deep.json --device-llvm %t/arena_sgemm.ll -o %t/short-deep 2>&1 | %FileCheck %s --check-prefix=REJECT4

// ABI1: "args": [
// ABI1: {
// ABI1: "access": "read"
// ABI1: "binding": "_VRC_Input"
// ABI1: "index": 0
// ABI1: "kind": "buffer"
// ABI1: }
// ABI1: {
// ABI1: "access": "read"
// ABI1: "binding": "_VRC_Input1"
// ABI1: "index": 1
// ABI1: "kind": "buffer"
// ABI1: }
// ABI1: {
// ABI1: "access": "write"
// ABI1: "binding": "SV_Target"
// ABI1: "index": 2
// ABI1: "kind": "buffer"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg3"
// ABI1: "index": 3
// ABI1: "kind": "i32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg4"
// ABI1: "index": 4
// ABI1: "kind": "i32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg5"
// ABI1: "index": 5
// ABI1: "kind": "i32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg6"
// ABI1: "index": 6
// ABI1: "kind": "i32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg7"
// ABI1: "index": 7
// ABI1: "kind": "i32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg8"
// ABI1: "index": 8
// ABI1: "kind": "i32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg9"
// ABI1: "index": 9
// ABI1: "kind": "i32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg10"
// ABI1: "index": 10
// ABI1: "kind": "i32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg11"
// ABI1: "index": 11
// ABI1: "kind": "i32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg12"
// ABI1: "index": 12
// ABI1: "kind": "f32"
// ABI1: }
// ABI1: ],
// ABI1: "scalar_payload_bytes": 40
// ABI1: "global_size": [
// ABI1-NEXT: 8192,
// ABI1-NEXT: 16,
// ABI1-NEXT: 1
// ABI1-NEXT: ],
// ABI1: "id": 249,
// ABI1: "name": "udonblas_arena_sgemm_strided_batched_large",
// ABI1: "shader": "kernels/kernel_249.shader"
// SHADER1COUNT1-COUNT-1: [loop]
// SHADER1COUNT1-NOT: [loop]
// SHADER1COUNT2-COUNT-1: [unroll]
// SHADER1COUNT2-NOT: [unroll]
// SHADER1COUNT3-COUNT-2: .Load(
// SHADER1COUNT3-NOT: .Load(
// ABI2: "args": [
// ABI2: {
// ABI2: "access": "read"
// ABI2: "binding": "_VRC_Input"
// ABI2: "index": 0
// ABI2: "kind": "buffer"
// ABI2: }
// ABI2: {
// ABI2: "access": "read"
// ABI2: "binding": "_VRC_Input1"
// ABI2: "index": 1
// ABI2: "kind": "buffer"
// ABI2: }
// ABI2: {
// ABI2: "access": "write"
// ABI2: "binding": "SV_Target"
// ABI2: "index": 2
// ABI2: "kind": "buffer"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg3"
// ABI2: "index": 3
// ABI2: "kind": "i32"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg4"
// ABI2: "index": 4
// ABI2: "kind": "i32"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg5"
// ABI2: "index": 5
// ABI2: "kind": "i32"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg6"
// ABI2: "index": 6
// ABI2: "kind": "i32"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg7"
// ABI2: "index": 7
// ABI2: "kind": "i32"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg8"
// ABI2: "index": 8
// ABI2: "kind": "i32"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg9"
// ABI2: "index": 9
// ABI2: "kind": "i32"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg10"
// ABI2: "index": 10
// ABI2: "kind": "i32"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg11"
// ABI2: "index": 11
// ABI2: "kind": "i32"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg12"
// ABI2: "index": 12
// ABI2: "kind": "f32"
// ABI2: }
// ABI2: ],
// ABI2: "scalar_payload_bytes": 40
// ABI2: "global_size": [
// ABI2-NEXT: 8192,
// ABI2-NEXT: 128,
// ABI2-NEXT: 1
// ABI2-NEXT: ],
// ABI2: "id": 252,
// ABI2: "name": "udonblas_arena_sgemm_strided_batched_wide",
// ABI2: "shader": "kernels/kernel_252.shader"
// SHADER2COUNT1-COUNT-1: [loop]
// SHADER2COUNT1-NOT: [loop]
// SHADER2COUNT2-COUNT-1: [unroll]
// SHADER2COUNT2-NOT: [unroll]
// SHADER2COUNT3-COUNT-2: .Load(
// SHADER2COUNT3-NOT: .Load(
// ABI3: "args": [
// ABI3: {
// ABI3: "access": "read"
// ABI3: "binding": "_VRC_Input"
// ABI3: "index": 0
// ABI3: "kind": "buffer"
// ABI3: }
// ABI3: {
// ABI3: "access": "read"
// ABI3: "binding": "_VRC_Input1"
// ABI3: "index": 1
// ABI3: "kind": "buffer"
// ABI3: }
// ABI3: {
// ABI3: "access": "write"
// ABI3: "binding": "SV_Target"
// ABI3: "index": 2
// ABI3: "kind": "buffer"
// ABI3: }
// ABI3: {
// ABI3: "binding": "_VRC_Arg3"
// ABI3: "index": 3
// ABI3: "kind": "i32"
// ABI3: }
// ABI3: {
// ABI3: "binding": "_VRC_Arg4"
// ABI3: "index": 4
// ABI3: "kind": "i32"
// ABI3: }
// ABI3: {
// ABI3: "binding": "_VRC_Arg5"
// ABI3: "index": 5
// ABI3: "kind": "i32"
// ABI3: }
// ABI3: {
// ABI3: "binding": "_VRC_Arg6"
// ABI3: "index": 6
// ABI3: "kind": "i32"
// ABI3: }
// ABI3: {
// ABI3: "binding": "_VRC_Arg7"
// ABI3: "index": 7
// ABI3: "kind": "i32"
// ABI3: }
// ABI3: {
// ABI3: "binding": "_VRC_Arg8"
// ABI3: "index": 8
// ABI3: "kind": "i32"
// ABI3: }
// ABI3: {
// ABI3: "binding": "_VRC_Arg9"
// ABI3: "index": 9
// ABI3: "kind": "i32"
// ABI3: }
// ABI3: {
// ABI3: "binding": "_VRC_Arg10"
// ABI3: "index": 10
// ABI3: "kind": "i32"
// ABI3: }
// ABI3: {
// ABI3: "binding": "_VRC_Arg11"
// ABI3: "index": 11
// ABI3: "kind": "i32"
// ABI3: }
// ABI3: {
// ABI3: "binding": "_VRC_Arg12"
// ABI3: "index": 12
// ABI3: "kind": "f32"
// ABI3: }
// ABI3: ],
// ABI3: "scalar_payload_bytes": 40
// ABI3: "global_size": [
// ABI3-NEXT: 8192,
// ABI3-NEXT: 16,
// ABI3-NEXT: 1
// ABI3-NEXT: ],
// ABI3: "id": 253,
// ABI3: "name": "udonblas_arena_sgemm_strided_batched_deep",
// ABI3: "shader": "kernels/kernel_253.shader"
// SHADER3COUNT1-COUNT-1: [loop]
// SHADER3COUNT1-NOT: [loop]
// SHADER3COUNT2-COUNT-1: [unroll]
// SHADER3COUNT2-NOT: [unroll]
// SHADER3COUNT3-COUNT-2: .Load(
// SHADER3COUNT3-NOT: .Load(
// REJECT4: gather proof: buffer index bounds are not proven within the declared extent for argument 1: inferred [0, 67108863] but capacity is 65536
