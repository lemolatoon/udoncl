// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -emit-llvm -c %S/../../../libraries/udononnxoperators/device/matmul_nbits.cl -o %t/q4.bc
// RUN: %vrccl --emit-native-device-bundle %S/Inputs/matmul-nbits-packed-funnel.json --device-llvm %t/q4.bc -o %t/bundle
// RUN: %FileCheck %s < %t/bundle/kernels/kernel_235.hlsl

// CHECK: Texture2D<float4>
// CHECK: _VRC_Funnel(
// CHECK: float4 frag(
// CHECK: = _VRC_Funnel(
