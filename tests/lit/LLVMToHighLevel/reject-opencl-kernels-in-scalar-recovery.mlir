// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -O0 -g -cl-kernel-arg-info -Xclang -finclude-default-header -S -emit-llvm %S/../../infrastructure/fixtures/saxpy-frontend.cl -o %t.saxpy.ll
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -O0 -g -cl-kernel-arg-info -Xclang -finclude-default-header -S -emit-llvm %S/../../infrastructure/fixtures/reduction-frontend.cl -o %t.reduction.ll
// RUN: %vrc-translate --import-llvm %t.saxpy.ll > %t.saxpy
// RUN: %vrc-translate --import-llvm %t.reduction.ll > %t.reduction
// RUN: not %vrc-opt --vrc-raise-llvm-to-scalar %t.saxpy > %t.saxpy.out 2> %t.saxpy.err
// RUN: not %vrc-opt --vrc-raise-llvm-to-scalar %t.reduction > %t.reduction.out 2> %t.reduction.err
// RUN: %FileCheck %s --check-prefix=REJECT < %t.saxpy.err
// RUN: %FileCheck %s --check-prefix=REJECT < %t.reduction.err
// RUN: %FileCheck %s --check-prefix=EMPTY --allow-empty < %t.saxpy.out
// RUN: %FileCheck %s --check-prefix=EMPTY --allow-empty < %t.reduction.out
// RUN: %vrc-opt --vrc-raise-llvm-to-scalar --verify-diagnostics %s

// REJECT: error: cannot raise
// EMPTY-NOT: {{.}}

module {
  // expected-error@+1 {{calling convention}}
  llvm.func spir_kernelcc @kernel() {
    llvm.return
  }
}
