// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/../../../libraries/udondnn/device/large_pooling.cl -o %t/large-pooling.ll
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/large-pooling-bundle-bundle.json --device-llvm %t/large-pooling.ll -o %t/bundle
// RUN: %FileCheck %s --check-prefix=ABI1 < %t/bundle/manifest.json
// RUN: %FileCheck %s --check-prefix=SHADER1 < %t/bundle/kernels/kernel_231.hlsl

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
// ABI1: "kind": "i32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg13"
// ABI1: "index": 13
// ABI1: "kind": "f32"
// ABI1: }
// ABI1: {
// ABI1: "binding": "_VRC_Arg14"
// ABI1: "index": 14
// ABI1: "kind": "f32"
// ABI1: }
// ABI1: ],
// ABI1: "scalar_payload_bytes": 48
// ABI1: "global_size": [
// ABI1-NEXT: 8192,
// ABI1-NEXT: 2,
// ABI1-NEXT: 1
// ABI1-NEXT: ],
// ABI1: "id": 231,
// ABI1: "name": "udondnn_large_pooling_forward",
// ABI1: "shader": "kernels/kernel_231.shader"
// SHADER1-DAG: uint(position.x)
// SHADER1-DAG: uint(position.y)
// SHADER1-DAG: _VRC_Input.Load
// SHADER1-DAG: _VRC_Input1.Load
