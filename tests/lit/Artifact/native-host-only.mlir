// RUN: %vrccl --emit-linked-artifact --target=native --native-mode=all --host-mlir %s --omit-intermediate-ir -o %t
// RUN: %FileCheck %s --check-prefixes=HOST,SYNC < %t/sync/manifest.json
// RUN: %FileCheck %s --check-prefixes=HOST,ASYNC < %t/async/manifest.json
// RUN: %FileCheck %s --check-prefixes=HOST,SCHEDULED < %t/scheduled/manifest.json

// HOST-DAG: "kernels": []
// HOST-DAG: "c_symbol": "answer"
// SYNC-DAG: "native_mode": "sync"
// ASYNC-DAG: "native_mode": "async"
// SCHEDULED-DAG: "native_mode": "scheduled"

module attributes {udoncl.program = "native_host_only"} {
  func.func @answer() -> i32 attributes {udoncl.export} {
    %value = arith.constant 42 : i32
    return %value : i32
  }
}
