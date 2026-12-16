// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/../../../libraries/udondnn/device/large_pointwise.cl -o %t/large-pointwise.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-pointwise-bundle-udondnn_large_activation_forward-bundle.json --device-llvm %t/large-pointwise.ll -o %t/udondnn_large_activation_forward-bundle
// RUN: %FileCheck %s --check-prefix=ABI1 < %t/udondnn_large_activation_forward-bundle/manifest.json
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-pointwise-bundle-udondnn_large_op_tensor-bundle.json --device-llvm %t/large-pointwise.ll -o %t/udondnn_large_op_tensor-bundle
// RUN: %FileCheck %s --check-prefix=ABI2 < %t/udondnn_large_op_tensor-bundle/manifest.json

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
// ABI1: "kind": "f32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg7"
// ABI1: "index": 7
// ABI1: "kind": "f32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg8"
// ABI1: "index": 8
// ABI1: "kind": "f32"
// ABI1: }
// ABI1: ],
// ABI1: "scalar_payload_bytes": 24
// ABI1: "global_size": [
// ABI1-NEXT: 8192,
// ABI1-NEXT: 2,
// ABI1-NEXT: 1
// ABI1-NEXT: ],
// ABI1: "id": 233,
// ABI1: "name": "udondnn_large_activation_forward",
// ABI1: "shader": "kernels/kernel_233.shader"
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
// ABI2: "access": "write"
// ABI2: "binding": "SV_Target"
// ABI2: "index": 3
// ABI2: "kind": "buffer"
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
// ABI2: {
// ABI2: "binding": "_VRC_Arg13"
// ABI2: "index": 13
// ABI2: "kind": "f32"
// ABI2: }
// ABI2: {
// ABI2: "binding": "_VRC_Arg14"
// ABI2: "index": 14
// ABI2: "kind": "f32"
// ABI2: }
// ABI2: ],
// ABI2: "scalar_payload_bytes": 44
// ABI2: "global_size": [
// ABI2-NEXT: 8192,
// ABI2-NEXT: 16,
// ABI2-NEXT: 1
// ABI2-NEXT: ],
// ABI2: "id": 234,
// ABI2: "name": "udondnn_large_op_tensor",
// ABI2: "shader": "kernels/kernel_234.shader"
