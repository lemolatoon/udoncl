// REQUIRES: triton
// DEFINE: %{fixtures} = %S/../../infrastructure/triton
// DEFINE: %{c} = %clang -target spir-unknown-unknown -std=c11 -nostdlibinc -O1 -fno-inline -fomit-frame-pointer -ffp-contract=off -I %S/../../../include -I %S/../../../third_party/OpenCL-Headers -c -emit-llvm
// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %vrc-opt %{fixtures}/dual_output.ttir --vrc-lower-triton-to-gather="buffer-sizes=16,16,16 program-grid=1,1,1" --canonicalize -o %t/dual.mlir
// RUN: %vrccl --emit-user-kernel-launcher %S/Inputs/dual-output-launch.json --user-device-mlir %t/dual.mlir -o %t/dual-launch.mlir
// RUN: %FileCheck %s --check-prefix=LAUNCH < %t/dual-launch.mlir
// RUN: %{c} %{fixtures}/dual_output_host.c -o %t/dual.bc
// RUN: %vrccl --emit-opencl-user-kernels %t/dual.bc --user-device-mlir %t/dual.mlir -o %t/dual-headers
// RUN: %FileCheck %s --check-prefix=DUAL < %t/dual-headers/udoncl_aot_user_dispatch.h

// RUN: %vrc-opt %{fixtures}/in_place.ttir --vrc-lower-triton-to-gather="buffer-sizes=16 program-grid=1,1,1" --canonicalize -o %t/in-place.mlir
// RUN: %vrccl --emit-user-kernel-launcher %S/Inputs/in-place-launch.json --user-device-mlir %t/in-place.mlir -o %t/in-place-launch.mlir
// RUN: %FileCheck %s --check-prefixes=LAUNCH,INPLACE < %t/in-place-launch.mlir
// RUN: %{c} %{fixtures}/in_place_host.c -o %t/in-place.bc
// RUN: %vrccl --emit-opencl-user-kernels %t/in-place.bc --user-device-mlir %t/in-place.mlir -o %t/in-place-headers
// RUN: %FileCheck %s --check-prefix=ALIAS < %t/in-place-headers/udoncl_aot_user_dispatch.h

// RUN: %vrc-opt %{fixtures}/long_row_sum.ttir --vrc-lower-triton-to-gather="buffer-sizes=24579,3 program-grid=3,1,1" --canonicalize -o %t/reduction.mlir
// RUN: %vrccl --emit-user-kernel-launcher %S/Inputs/long-row-launch.json --user-device-mlir %t/reduction.mlir -o %t/reduction-launch.mlir
// RUN: %FileCheck %s --check-prefix=LAUNCH < %t/reduction-launch.mlir
// RUN: not %vrccl --emit-user-kernel-launcher %S/Inputs/long-row-launch-invalid-grid.json --user-device-mlir %t/reduction.mlir -o %t/invalid.mlir 2>&1 | %FileCheck %s --check-prefix=GRID

// All three typed launchers expose one logical OpenCL enqueue. The in-place
// launcher sets one pointer, and the split launcher retains all three
// resources through completion.
// INPLACE: llvm.call @clSetKernelArg
// INPLACE-NOT: llvm.call @clSetKernelArg
// LAUNCH: llvm.call @clEnqueueNDRangeKernel
// LAUNCH-NOT: llvm.call @clEnqueueNDRangeKernel
// DUAL: udoncl_pending_resource_add(buffer0)
// DUAL: udoncl_pending_resource_add(buffer1)
// DUAL: udoncl_pending_resource_add(buffer2)
// DUAL: return udoncl_finish_enqueue(
// DUAL-NOT: return udoncl_finish_enqueue(
// ALIAS: CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY
// ALIAS: return udoncl_finish_enqueue(
// ALIAS-NOT: return udoncl_finish_enqueue(
// GRID: verified logical Triton program grid
