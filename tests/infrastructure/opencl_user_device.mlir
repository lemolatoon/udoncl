module {
  gpu.module @mlir_scale_device {
    gpu.func @mlir_scale(%input: memref<32xf32>, %output: memref<32xf32>,
                         %factor: f32) kernel attributes {
      known_block_size = array<i32: 1, 1, 1>,
      known_grid_size = array<i32: 32, 1, 1>,
      vrc.profile = "gather-f32", vrc.synthesized_kernel,
      vrc.triton_program_grid = array<i32: 4, 1, 1>, vrc.words = 32 : i32
    } {
      %index = gpu.global_id x
      %value = memref.load %input[%index] : memref<32xf32>
      %scaled = arith.mulf %value, %factor : f32
      memref.store %scaled, %output[%index] : memref<32xf32>
      gpu.return
    }
  }
}
