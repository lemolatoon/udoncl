module {
  gpu.module @weighted_device {
    gpu.func @weighted(%x: memref<64xf32>, %partials: memref<1xf32>, %weight: memref<64xf32>,
                      %y: memref<64xf32>, %epsilon: f32) kernel
        attributes {known_block_size = array<i32: 1, 1, 1>,
                    known_grid_size = array<i32: 64, 1, 1>,
                    vrc.profile = "gather-f32", vrc.synthesized_kernel, vrc.words = 64 : i32} {
      %index = gpu.global_id x
      %value = memref.load %x[%index] : memref<64xf32>
      memref.store %value, %y[%index] : memref<64xf32>
      gpu.return
    }
  }
}
