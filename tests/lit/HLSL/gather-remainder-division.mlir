// RUN: %vrc-opt --vrc-prove-synthesized-gather-kernels --vrc-lower-gather-device %s | %vrc-translate --emit-fragment-hlsl - | %FileCheck %s

// D3DCompile (FXC) miscompiles an unsigned remainder by a power of two
// followed by a division by a power of two: `(x % 64u) / 2u` becomes a bit
// field extract of 6 bits at bit 7 instead of 5 bits, so ((x / 64) % 64) / 2
// gave 32 for x = 4096 (the row of a nearest Resize by two, which read the
// next channel). A remainder is emitted as `a - (a / b) * b`, which FXC
// compiles as written, in both the one-word-per-texel and the RGBA32 texel
// emitters.

// CHECK-LABEL: float4 frag(
// CHECK-NOT: % 64u
// CHECK: = ([[A:v[0-9]+]] - (([[A]] / [[B:v[0-9]+]]) * [[B]]));
// CHECK-LABEL: float4 frag(
// CHECK-NOT: % [[B2:v[0-9]+]])
// CHECK: = ([[A2:v[0-9]+]] - (([[A2]] / [[C:v[0-9]+]]) * [[C]]));

gpu.module @synthesized {
  gpu.func @word(%input: memref<1024xf32>, %out: memref<8192xf32>) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 8192, 1, 1>, vrc.kernel_id = 7 : i32, vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 8192 : i32} {
    %x = gpu.global_id x
    %i = arith.index_cast %x : index to i32
    %c2 = arith.constant 2 : i32
    %c64 = arith.constant 64 : i32
    %row = arith.divui %i, %c64 : i32
    %y = arith.remui %row, %c64 : i32
    %half = arith.divui %y, %c2 : i32
    %bounded = arith.minui %half, %c64 : i32
    %index = arith.index_cast %bounded : i32 to index
    %v = memref.load %input[%index] : memref<1024xf32>
    memref.store %v, %out[%x] : memref<8192xf32>
    gpu.return
  }
  gpu.func @texel(%input: memref<1024xf32>, %out: memref<8192xf32>) kernel attributes {known_block_size = array<i32: 1, 1, 1>, known_grid_size = array<i32: 8192, 1, 1>, vrc.kernel_id = 8 : i32, vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.texel_format = "rgba32_float", vrc.words = 8192 : i32} {
    %x = gpu.global_id x
    %i = arith.index_cast %x : index to i32
    %c2 = arith.constant 2 : i32
    %c64 = arith.constant 64 : i32
    %row = arith.divui %i, %c64 : i32
    %y = arith.remui %row, %c64 : i32
    %half = arith.divui %y, %c2 : i32
    %bounded = arith.minui %half, %c64 : i32
    %index = arith.index_cast %bounded : i32 to index
    %v = memref.load %input[%index] : memref<1024xf32>
    memref.store %v, %out[%x] : memref<8192xf32>
    gpu.return
  }
}
