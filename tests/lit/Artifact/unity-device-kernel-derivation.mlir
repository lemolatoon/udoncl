// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/../../../libraries/udondnn/device/large_pointwise.cl -o %t/0-large-pointwise.ll
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/../../../libraries/udonblas/device/arena_sgemm.cl -o %t/1-arena-sgemm.ll
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-device-kernel-derivation-derived.mlir --device-llvm %t/0-large-pointwise.ll -o %t/2-linked
// RUN: %vrccl --finalize-artifact %t/2-linked/artifact.mlir -o %t/3-finalized
// RUN: %vrccl --export-unity-artifact %t/3-finalized/artifact.mlir -o %t/4-derived
// RUN: %FileCheck %s --check-prefix=ABI4 < %t/4-derived/manifest.json
// RUN: not %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-device-kernel-derivation-unknown.mlir --device-llvm %t/0-large-pointwise.ll -o %t/5-linked 2>&1 | %FileCheck %s --check-prefix=REJECT5
// RUN: %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-device-kernel-derivation-sgemm.mlir --device-llvm %t/1-arena-sgemm.ll -o %t/6-linked
// RUN: %vrccl --finalize-artifact %t/6-linked/artifact.mlir -o %t/7-finalized
// RUN: %vrccl --export-unity-artifact %t/7-finalized/artifact.mlir -o %t/8-sgemm
// RUN: %FileCheck %s --check-prefix=ABI8 < %t/8-sgemm/manifest.json
// RUN: not %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-device-kernel-derivation-sgemm-outside.mlir --device-llvm %t/1-arena-sgemm.ll -o %t/9-linked 2>&1 | %FileCheck %s --check-prefix=REJECT9
// RUN: not %vrccl --emit-linked-artifact --host-mlir %S/Inputs/unity-device-kernel-derivation-derived.mlir -o %t/10-linked 2>&1 | %FileCheck %s --check-prefix=REJECT10

// ABI4: "global_size": [
// ABI4-NEXT: 8192,
// ABI4-NEXT: 16,
// ABI4-NEXT: 1
// ABI4-NEXT: ],
// ABI4: "id": 234,
// ABI4: "name": "udondnn_large_op_tensor",
// ABI4: "shader": "kernels/kernel_234.shader",
// ABI4-NOT: "shader": "kernels/kernel_
// REJECT5: the Unity Host dispatches Device kernel id 77, which is neither a UdonCL Device library kernel nor an OpenCL C kernel of the Host's Device libraries
// ABI8: "_VRC_Arg5"
// ABI8: "maximum": 8192,
// ABI8: "global_size": [
// ABI8-NEXT: 8192,
// ABI8-NEXT: 2,
// ABI8-NEXT: 1
// ABI8-NEXT: ],
// ABI8: "id": 221,
// ABI8: "name": "udonblas_arena_sgemm",
// ABI8: "shader": "kernels/kernel_221.shader",
// ABI8-NOT: "shader": "kernels/kernel_
// REJECT9: a dispatch of Device kernel udonblas_arena_sgemm (id 221) passes 8193 as argument 5, outside its library contract [1, 8192]
// REJECT10: the Unity Host dispatches the Device library kernels udondnn_large_op_tensor but no Device library is linked; add their Device libraries to DEVICE_LIBRARIES (--device-llvm)
