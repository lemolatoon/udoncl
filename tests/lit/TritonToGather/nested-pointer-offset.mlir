// REQUIRES: triton
// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-triton-to-gather="buffer-sizes=3,1 program-grid=1,1,1" --vrc-prove-synthesized-gather-kernels %s | %FileCheck %s

module {
  tt.func public @wrap(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>) {
    %delta = arith.constant -2147483648 : i32
    %first = tt.addptr %input, %delta : !tt.ptr<f32>, i32
    // expected-error @below {{nested Triton pointer offset does not have a provably bounded}}
    %address = tt.addptr %first, %delta : !tt.ptr<f32>, i32
    %value = tt.load %address : !tt.ptr<f32>
    tt.store %output, %value : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK: gpu.func @bounded
// CHECK-SAME: vrc.gather_proven
module {
  tt.func public @bounded(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>) {
    %delta = arith.constant 1 : i32
    %first = tt.addptr %input, %delta : !tt.ptr<f32>, i32
    %address = tt.addptr %first, %delta : !tt.ptr<f32>, i32
    %value = tt.load %address : !tt.ptr<f32>
    tt.store %output, %value : !tt.ptr<f32>
    tt.return
  }
}
