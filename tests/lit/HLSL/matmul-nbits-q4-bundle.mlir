// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/../../../libraries/udononnxoperators/device/matmul_nbits.cl -o %t/matmul-nbits-q4.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/matmul-nbits-q4-bundle-k5632.json --device-llvm %t/matmul-nbits-q4.ll -o %t/k5632
// RUN: %FileCheck %s --check-prefix=ABI1 < %t/k5632/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER1 < %t/k5632/kernels/kernel_235.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER1COUNT1 < %t/k5632/kernels/kernel_235.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER1COUNT2 < %t/k5632/kernels/kernel_235.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER1COUNT3 < %t/k5632/kernels/kernel_235.hlsl
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/matmul-nbits-q4-bundle-k2048.json --device-llvm %t/matmul-nbits-q4.ll -o %t/k2048
// RUN: %FileCheck %s --check-prefix=ABI2 < %t/k2048/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER2 < %t/k2048/kernels/kernel_235.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER2COUNT1 < %t/k2048/kernels/kernel_235.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER2COUNT2 < %t/k2048/kernels/kernel_235.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER2COUNT3 < %t/k2048/kernels/kernel_235.hlsl
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/matmul-nbits-q4-bundle-k145.json --device-llvm %t/matmul-nbits-q4.ll -o %t/k145
// RUN: %FileCheck %s --check-prefix=ABI3 < %t/k145/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER3 < %t/k145/kernels/kernel_235.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER3COUNT1 < %t/k145/kernels/kernel_235.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER3COUNT2 < %t/k145/kernels/kernel_235.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER3COUNT3 < %t/k145/kernels/kernel_235.hlsl
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/matmul-nbits-q4-bundle-short-scales.json --device-llvm %t/matmul-nbits-q4.ll -o %t/short-scales 2>&1 | %FileCheck %s --check-prefix=REJECT4
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/matmul-nbits-q4-bundle-zero-points-lm-head.json --device-llvm %t/matmul-nbits-q4.ll -o %t/zero-points-lm-head
// RUN: %FileCheck %s --check-prefix=ABI5 < %t/zero-points-lm-head/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER5 < %t/zero-points-lm-head/kernels/kernel_250.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER5COUNT1 < %t/zero-points-lm-head/kernels/kernel_250.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER5COUNT2 < %t/zero-points-lm-head/kernels/kernel_250.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER5COUNT3 < %t/zero-points-lm-head/kernels/kernel_250.hlsl
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/matmul-nbits-q4-bundle-zero-points-k145.json --device-llvm %t/matmul-nbits-q4.ll -o %t/zero-points-k145
// RUN: %FileCheck %s --check-prefix=ABI6 < %t/zero-points-k145/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER6 < %t/zero-points-k145/kernels/kernel_250.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER6COUNT1 < %t/zero-points-k145/kernels/kernel_250.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER6COUNT2 < %t/zero-points-k145/kernels/kernel_250.hlsl
// RUN: %FileCheck %s --check-prefix=SHADER6COUNT3 < %t/zero-points-k145/kernels/kernel_250.hlsl
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/matmul-nbits-q4-bundle-short-zero-points.json --device-llvm %t/matmul-nbits-q4.ll -o %t/short-zero-points 2>&1 | %FileCheck %s --check-prefix=REJECT7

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
// ABI1: "access": "read"
// ABI1: "binding": "_VRC_Input2"
// ABI1: "index": 2
// ABI1: "kind": "buffer"
// ABI1: }
// ABI1: {
// ABI1: "access": "read"
// ABI1: "binding": "_VRC_Input3"
// ABI1: "index": 3
// ABI1: "kind": "buffer"
// ABI1: }
// ABI1: {
// ABI1: "access": "write"
// ABI1: "binding": "SV_Target"
// ABI1: "index": 4
// ABI1: "kind": "buffer"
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
// ABI1: ],
// ABI1: "scalar_payload_bytes": 24
// ABI1: "global_size": [
// ABI1-NEXT: 8192,
// ABI1-NEXT: 16,
// ABI1-NEXT: 1
// ABI1-NEXT: ],
// ABI1: "id": 235,
// ABI1: "name": "udononnx_matmul_nbits_q4",
// ABI1: "shader": "kernels/kernel_235.shader"
// SHADER1-DAG: [flatten] if
// SHADER1COUNT1-COUNT-3: [loop]
// SHADER1COUNT1-NOT: [loop]
// SHADER1COUNT2-COUNT-2: [unroll]
// SHADER1COUNT2-NOT: [unroll]
// SHADER1COUNT3-COUNT-41: .Load(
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
// ABI2: "access": "read"
// ABI2: "binding": "_VRC_Input2"
// ABI2: "index": 2
// ABI2: "kind": "buffer"
// ABI2: }
// ABI2: {
// ABI2: "access": "read"
// ABI2: "binding": "_VRC_Input3"
// ABI2: "index": 3
// ABI2: "kind": "buffer"
// ABI2: }
// ABI2: {
// ABI2: "access": "write"
// ABI2: "binding": "SV_Target"
// ABI2: "index": 4
// ABI2: "kind": "buffer"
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
// ABI2: ],
// ABI2: "scalar_payload_bytes": 24
// ABI2: "global_size": [
// ABI2-NEXT: 8192,
// ABI2-NEXT: 16,
// ABI2-NEXT: 1
// ABI2-NEXT: ],
// ABI2: "id": 235,
// ABI2: "name": "udononnx_matmul_nbits_q4",
// ABI2: "shader": "kernels/kernel_235.shader"
// SHADER2-DAG: [flatten] if
// SHADER2COUNT1-COUNT-3: [loop]
// SHADER2COUNT1-NOT: [loop]
// SHADER2COUNT2-COUNT-2: [unroll]
// SHADER2COUNT2-NOT: [unroll]
// SHADER2COUNT3-COUNT-41: .Load(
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
// ABI3: "access": "read"
// ABI3: "binding": "_VRC_Input2"
// ABI3: "index": 2
// ABI3: "kind": "buffer"
// ABI3: }
// ABI3: {
// ABI3: "access": "read"
// ABI3: "binding": "_VRC_Input3"
// ABI3: "index": 3
// ABI3: "kind": "buffer"
// ABI3: }
// ABI3: {
// ABI3: "access": "write"
// ABI3: "binding": "SV_Target"
// ABI3: "index": 4
// ABI3: "kind": "buffer"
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
// ABI3: ],
// ABI3: "scalar_payload_bytes": 24
// ABI3: "global_size": [
// ABI3-NEXT: 8192,
// ABI3-NEXT: 16,
// ABI3-NEXT: 1
// ABI3-NEXT: ],
// ABI3: "id": 235,
// ABI3: "name": "udononnx_matmul_nbits_q4",
// ABI3: "shader": "kernels/kernel_235.shader"
// SHADER3-DAG: [flatten] if
// SHADER3COUNT1-COUNT-3: [loop]
// SHADER3COUNT1-NOT: [loop]
// SHADER3COUNT2-COUNT-2: [unroll]
// SHADER3COUNT2-NOT: [unroll]
// SHADER3COUNT3-COUNT-41: .Load(
// SHADER3COUNT3-NOT: .Load(
// REJECT4: gather proof: buffer index bounds are not proven within the declared extent for argument 2: inferred [0, 4095] but capacity is 4095
// ABI5: "args": [
// ABI5: {
// ABI5: "access": "read"
// ABI5: "binding": "_VRC_Input"
// ABI5: "index": 0
// ABI5: "kind": "buffer"
// ABI5: }
// ABI5: {
// ABI5: "access": "read"
// ABI5: "binding": "_VRC_Input1"
// ABI5: "index": 1
// ABI5: "kind": "buffer"
// ABI5: }
// ABI5: {
// ABI5: "access": "read"
// ABI5: "binding": "_VRC_Input2"
// ABI5: "index": 2
// ABI5: "kind": "buffer"
// ABI5: }
// ABI5: {
// ABI5: "access": "read"
// ABI5: "binding": "_VRC_Input3"
// ABI5: "index": 3
// ABI5: "kind": "buffer"
// ABI5: }
// ABI5: {
// ABI5: "access": "read"
// ABI5: "binding": "_VRC_Input4"
// ABI5: "index": 4
// ABI5: "kind": "buffer"
// ABI5: }
// ABI5: {
// ABI5: "access": "write"
// ABI5: "binding": "SV_Target"
// ABI5: "index": 5
// ABI5: "kind": "buffer"
// ABI5: }
// ABI5: {
// ABI5: "binding": "_VRC_Arg6"
// ABI5: "index": 6
// ABI5: "kind": "i32"
// ABI5: }
// ABI5: {
// ABI5: "binding": "_VRC_Arg7"
// ABI5: "index": 7
// ABI5: "kind": "i32"
// ABI5: }
// ABI5: {
// ABI5: "binding": "_VRC_Arg8"
// ABI5: "index": 8
// ABI5: "kind": "i32"
// ABI5: }
// ABI5: {
// ABI5: "binding": "_VRC_Arg9"
// ABI5: "index": 9
// ABI5: "kind": "i32"
// ABI5: }
// ABI5: {
// ABI5: "binding": "_VRC_Arg10"
// ABI5: "index": 10
// ABI5: "kind": "i32"
// ABI5: }
// ABI5: {
// ABI5: "binding": "_VRC_Arg11"
// ABI5: "index": 11
// ABI5: "kind": "i32"
// ABI5: }
// ABI5: ],
// ABI5: "scalar_payload_bytes": 24
// ABI5: "global_size": [
// ABI5-NEXT: 8192,
// ABI5-NEXT: 16,
// ABI5-NEXT: 1
// ABI5-NEXT: ],
// ABI5: "id": 250,
// ABI5: "name": "udononnx_matmul_nbits_q4_zero_points",
// ABI5: "shader": "kernels/kernel_250.shader"
// SHADER5-DAG: [flatten] if
// SHADER5COUNT1-COUNT-3: [loop]
// SHADER5COUNT1-NOT: [loop]
// SHADER5COUNT2-COUNT-2: [unroll]
// SHADER5COUNT2-NOT: [unroll]
// SHADER5COUNT3-COUNT-43: .Load(
// SHADER5COUNT3-NOT: .Load(
// ABI6: "args": [
// ABI6: {
// ABI6: "access": "read"
// ABI6: "binding": "_VRC_Input"
// ABI6: "index": 0
// ABI6: "kind": "buffer"
// ABI6: }
// ABI6: {
// ABI6: "access": "read"
// ABI6: "binding": "_VRC_Input1"
// ABI6: "index": 1
// ABI6: "kind": "buffer"
// ABI6: }
// ABI6: {
// ABI6: "access": "read"
// ABI6: "binding": "_VRC_Input2"
// ABI6: "index": 2
// ABI6: "kind": "buffer"
// ABI6: }
// ABI6: {
// ABI6: "access": "read"
// ABI6: "binding": "_VRC_Input3"
// ABI6: "index": 3
// ABI6: "kind": "buffer"
// ABI6: }
// ABI6: {
// ABI6: "access": "read"
// ABI6: "binding": "_VRC_Input4"
// ABI6: "index": 4
// ABI6: "kind": "buffer"
// ABI6: }
// ABI6: {
// ABI6: "access": "write"
// ABI6: "binding": "SV_Target"
// ABI6: "index": 5
// ABI6: "kind": "buffer"
// ABI6: }
// ABI6: {
// ABI6: "binding": "_VRC_Arg6"
// ABI6: "index": 6
// ABI6: "kind": "i32"
// ABI6: }
// ABI6: {
// ABI6: "binding": "_VRC_Arg7"
// ABI6: "index": 7
// ABI6: "kind": "i32"
// ABI6: }
// ABI6: {
// ABI6: "binding": "_VRC_Arg8"
// ABI6: "index": 8
// ABI6: "kind": "i32"
// ABI6: }
// ABI6: {
// ABI6: "binding": "_VRC_Arg9"
// ABI6: "index": 9
// ABI6: "kind": "i32"
// ABI6: }
// ABI6: {
// ABI6: "binding": "_VRC_Arg10"
// ABI6: "index": 10
// ABI6: "kind": "i32"
// ABI6: }
// ABI6: {
// ABI6: "binding": "_VRC_Arg11"
// ABI6: "index": 11
// ABI6: "kind": "i32"
// ABI6: }
// ABI6: ],
// ABI6: "scalar_payload_bytes": 24
// ABI6: "global_size": [
// ABI6-NEXT: 8192,
// ABI6-NEXT: 16,
// ABI6-NEXT: 1
// ABI6-NEXT: ],
// ABI6: "id": 250,
// ABI6: "name": "udononnx_matmul_nbits_q4_zero_points",
// ABI6: "shader": "kernels/kernel_250.shader"
// SHADER6-DAG: [flatten] if
// SHADER6COUNT1-COUNT-3: [loop]
// SHADER6COUNT1-NOT: [loop]
// SHADER6COUNT2-COUNT-2: [unroll]
// SHADER6COUNT2-NOT: [unroll]
// SHADER6COUNT3-COUNT-43: .Load(
// SHADER6COUNT3-NOT: .Load(
// REJECT7: gather proof: buffer index bounds are not proven within the declared extent for argument 3: inferred [0, 511] but capacity is 511
