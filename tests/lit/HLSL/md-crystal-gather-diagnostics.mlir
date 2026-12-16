// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: %python %S/Inputs/md-crystal-invalid.py output-oob < %S/../../infrastructure/fixtures/md-crystal/device.cl > %t/output-oob.cl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -DMD_DRIFT=1 -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %t/output-oob.cl -o %t/output-oob.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/md-crystal-drift.json --device-llvm %t/output-oob.ll -o %t/output-oob 2>&1 | %FileCheck %s --check-prefix=REJECT0
// RUN: not test -e %t/output-oob/manifest.json
// RUN: %python %S/Inputs/md-crystal-invalid.py input-oob < %S/../../infrastructure/fixtures/md-crystal/device.cl > %t/input-oob.cl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -DMD_DRIFT=1 -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %t/input-oob.cl -o %t/input-oob.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/md-crystal-drift.json --device-llvm %t/input-oob.ll -o %t/input-oob 2>&1 | %FileCheck %s --check-prefix=REJECT1
// RUN: not test -e %t/input-oob/manifest.json
// RUN: %python %S/Inputs/md-crystal-invalid.py scatter < %S/../../infrastructure/fixtures/md-crystal/device.cl > %t/scatter.cl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -DMD_DRIFT=1 -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %t/scatter.cl -o %t/scatter.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/md-crystal-drift.json --device-llvm %t/scatter.ll -o %t/scatter 2>&1 | %FileCheck %s --check-prefix=REJECT2
// RUN: not test -e %t/scatter/manifest.json
// RUN: %python %S/Inputs/md-crystal-invalid.py write-input < %S/../../infrastructure/fixtures/md-crystal/device.cl > %t/write-input.cl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -DMD_DRIFT=1 -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %t/write-input.cl -o %t/write-input.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/md-crystal-drift.json --device-llvm %t/write-input.ll -o %t/write-input 2>&1 | %FileCheck %s --check-prefix=REJECT3
// RUN: not test -e %t/write-input/manifest.json
// RUN: %python %S/Inputs/md-crystal-invalid.py barrier < %S/../../infrastructure/fixtures/md-crystal/device.cl > %t/barrier.cl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -DMD_DRIFT=1 -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %t/barrier.cl -o %t/barrier.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/md-crystal-drift.json --device-llvm %t/barrier.ll -o %t/barrier 2>&1 | %FileCheck %s --check-prefix=REJECT4
// RUN: not test -e %t/barrier/manifest.json
// RUN: %python %S/Inputs/md-crystal-invalid.py wrong-dimension < %S/../../infrastructure/fixtures/md-crystal/device.cl > %t/wrong-dimension.cl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -DMD_DRIFT=1 -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %t/wrong-dimension.cl -o %t/wrong-dimension.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/md-crystal-drift.json --device-llvm %t/wrong-dimension.ll -o %t/wrong-dimension 2>&1 | %FileCheck %s --check-prefix=REJECT5
// RUN: not test -e %t/wrong-dimension/manifest.json
// RUN: %python %S/Inputs/md-crystal-invalid.py unbounded-loop < %S/../../infrastructure/fixtures/md-crystal/device.cl > %t/unbounded-loop.cl
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -DMD_DRIFT=1 -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %t/unbounded-loop.cl -o %t/unbounded-loop.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/md-crystal-drift.json --device-llvm %t/unbounded-loop.ll -o %t/unbounded-loop 2>&1 | %FileCheck %s --check-prefix=REJECT6
// RUN: not test -e %t/unbounded-loop/manifest.json
// RUN: %clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -cl-kernel-arg-info -DMD_DRIFT=1 -O0 -Xclang -disable-O0-optnone -fomit-frame-pointer -ffp-contract=off -S -emit-llvm %S/../../infrastructure/fixtures/md-crystal/device.cl -o %t/original.ll
// RUN: %python %S/Inputs/md-crystal-invalid.py padded-f32 < %t/original.ll > %t/padded-f32.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/md-crystal-drift.json --device-llvm %t/padded-f32.ll -o %t/padded-f32 2>&1 | %FileCheck %s --check-prefix=REJECT7
// RUN: not test -e %t/padded-f32/manifest.json
// RUN: %python %S/Inputs/md-crystal-invalid.py global-pointer64 < %t/original.ll > %t/global-pointer64.ll
// RUN: not %vrccl --emit-native-device-bundle %S/Inputs/md-crystal-drift.json --device-llvm %t/global-pointer64.ll -o %t/global-pointer64 2>&1 | %FileCheck %s --check-prefix=REJECT8
// RUN: not test -e %t/global-pointer64/manifest.json

// REJECT0: buffer index bounds
// REJECT1: buffer index bounds
// REJECT2: output[global_id]
// REJECT3: output[global_id]
// REJECT4: unsupported builtin
// REJECT5: global ids must uniquely match the declared 1D/2D extent
// REJECT6: structurally proven finite induction bound
// REJECT7: four-byte f32 and 32-bit global pointer/index layout
// REJECT8: four-byte f32 and 32-bit global pointer/index layout
