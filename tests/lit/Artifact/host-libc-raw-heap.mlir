// DEFINE: %{inputs} = %S/Inputs/host-libc
// DEFINE: %{host_cc} = %clang -target spir-unknown-unknown -x c -std=c11 -nostdlibinc -I%S/../../../include -Xclang -fdefault-calling-conv=cdecl -O1 -fno-inline -fno-discard-value-names -fomit-frame-pointer -ffp-contract=off -emit-llvm
// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %{host_cc} -c %{inputs}/raw-sort.c -o %t/raw-sort.bc
// RUN: %vrccl --emit-linked-artifact --host-llvm %t/raw-sort.bc --host-link-library %{inputs}/raw-sort-stubs.mlir -o %t/linked
// RUN: %vrccl --finalize-artifact %t/linked/artifact.mlir -o %t/finalized
// RUN: %vrccl --export-unity-artifact %t/finalized/artifact.mlir -o %t/bundle
// RUN: cat %t/bundle/storage-report.json %t/bundle/host.uasm | %FileCheck %s --check-prefix=HEAP

// The sort extern takes the actual backing heap, the address of values in
// words, and the requested count. The other raw loads use the same heap.
// HEAP: "raw_objects": [
// HEAP: "alignment": 4,
// HEAP-NEXT: "base": [[#BASE:]],
// HEAP-NEXT: "bytes": 16,
// HEAP-NEXT: "kind": "global",
// HEAP-NEXT: "name": "values",
// HEAP: .data_start
// HEAP-DAG: [[HEAP:__vrc_raw_heap]]: %SystemInt32Array, null
// HEAP-DAG: [[BASE_SLOT:[a-zA-Z_0-9]+]]: %SystemInt32, [[#BASE]]{{$}}
// HEAP-DAG: [[SHIFT:[a-zA-Z_0-9]+]]: %SystemInt32, 2{{$}}
// HEAP-DAG: [[COUNT:__[0-9]+_count__param]]: %SystemInt32, null
// HEAP: HeapWords:
// HEAP-NEXT: PUSH, [[HEAP]]
// HEAP-NEXT: PUSH, {{.+}}
// HEAP-NEXT: EXTERN, "SystemInt32Array.__get_Length__SystemInt32"
// HEAP-NOT: SystemArray.__Sort__
// HEAP: {{__([0-9]+)_SortValues}}:
// HEAP: PUSH, [[BASE_SLOT]]
// HEAP-NEXT: PUSH, [[COPY:[a-zA-Z_0-9]+]]
// HEAP-NEXT: COPY
// HEAP-NEXT: PUSH, [[COPY]]
// HEAP-NEXT: PUSH, [[SHIFT]]
// HEAP-NEXT: PUSH, [[INDEX:[a-zA-Z_0-9]+]]
// HEAP-NEXT: EXTERN, "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__SystemInt32"
// HEAP-NEXT: PUSH, [[HEAP]]
// HEAP-NEXT: PUSH, [[INDEX]]
// HEAP-NEXT: PUSH, [[COUNT]]
// HEAP-NEXT: EXTERN, "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"
// HEAP-NEXT: PUSH, [[HEAP]]
// HEAP-NEXT: PUSH, {{.+}}
// HEAP-NEXT: PUSH, {{.+}}
// HEAP-NEXT: EXTERN, "SystemInt32Array.__Get__SystemInt32__SystemInt32"
// HEAP-NEXT: PUSH, [[HEAP]]
// HEAP-NEXT: PUSH, {{.+}}
// HEAP-NEXT: PUSH, {{.+}}
// HEAP-NEXT: EXTERN, "SystemInt32Array.__Get__SystemInt32__SystemInt32"
// HEAP-NOT: SystemArray.__Sort__
