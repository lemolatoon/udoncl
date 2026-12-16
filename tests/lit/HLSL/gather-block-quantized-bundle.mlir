// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/../../../libraries/udononnxoperators/device/reindex.cl -o %t/reindex.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/gather-block-quantized-bundle-library.json --device-llvm %t/reindex.ll -o %t/library
// RUN: %FileCheck %s --check-prefix=ABI1 < %t/library/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER1COUNT1 < %t/library/kernels/kernel_251.hlsl
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/gather-block-quantized-bundle-lfm2.json --device-llvm %t/reindex.ll -o %t/lfm2
// RUN: %FileCheck %s --check-prefix=ABI2 < %t/lfm2/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER2COUNT1 < %t/lfm2/kernels/kernel_251.hlsl
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/gather-block-quantized-bundle-short-data.json --device-llvm %t/reindex.ll -o %t/short-data 2>&1 | %FileCheck %s --check-prefix=REJECT3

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
// ABI1: ],
// ABI1: "scalar_payload_bytes": 12
// ABI1: "global_size": [
// ABI1-NEXT: 16384,
// ABI1-NEXT: 1,
// ABI1-NEXT: 1
// ABI1-NEXT: ],
// ABI1: "id": 251,
// ABI1: "name": "udononnx_gather_block_quantized_q4",
// ABI1: "shader": "kernels/kernel_251.shader"
// SHADER1COUNT1-COUNT-5: .Load(
// SHADER1COUNT1-NOT: .Load(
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
// ABI2: ],
// ABI2: "scalar_payload_bytes": 12
// ABI2: "global_size": [
// ABI2-NEXT: 16384,
// ABI2-NEXT: 1,
// ABI2-NEXT: 1
// ABI2-NEXT: ],
// ABI2: "id": 251,
// ABI2: "name": "udononnx_gather_block_quantized_q4",
// ABI2: "shader": "kernels/kernel_251.shader"
// SHADER2COUNT1-COUNT-5: .Load(
// SHADER2COUNT1-NOT: .Load(
// REJECT3: gather proof: buffer index bounds are not proven within the declared extent for argument 1: inferred [0, 16777215] but capacity is 16777215
