"""Check native RMSNorm kernel import contracts independently of Triton."""

from pathlib import Path
import subprocess
import sys
import tempfile


def kernel(name, args, words, store):
    return f'''module {{
  gpu.module @{name}_device {{
    gpu.func @{name}({args}) kernel attributes {{known_block_size = array<i32: 1, 1, 1>,
        known_grid_size = array<i32: {words}, 1, 1>, vrc.profile = "gather-f32",
        vrc.synthesized_kernel, vrc.words = {words} : i32}} {{
      %index = gpu.global_id x
      %value = memref.load %x[%index] : memref<64xf32>
      {store}
      gpu.return
    }}
  }}
}}
'''


def main(optimizer):
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        graph = directory / 'graph.mlir'
        reduce = directory / 'reduce.mlir'
        finalize = directory / 'finalize.mlir'
        graph.write_text('module {}\n', encoding='utf-8')
        reduce.write_text(kernel('square_sum', '%x: memref<64xf32>, %y: memref<1xf32>', 1,
                                 'memref.store %value, %y[%index] : memref<1xf32>'),
                          encoding='utf-8')
        finalize_ir = kernel('weighted', '%x: memref<64xf32>, %partials: memref<1xf32>, '
                             '%weight: memref<64xf32>, %y: memref<64xf32>, %epsilon: f32', 64,
                             'memref.store %value, %y[%index] : memref<64xf32>')
        finalize.write_text(finalize_ir, encoding='utf-8')
        command = [optimizer, str(graph), '--udoncl-import-rms-norm-device-variant='
                   f'reduce={reduce.as_posix()} finalize={finalize.as_posix()}']
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert '@square_sum_device::@square_sum' in result.stdout, result.stdout
        assert '@weighted_device::@weighted' in result.stdout, result.stdout

        finalize.write_text(finalize_ir.replace('partials: memref<1xf32>',
                                                'partials: memref<2xf32>'), encoding='utf-8')
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode != 0 and 'finalize ABI' in result.stderr, result.stderr

        finalize.write_text(finalize_ir.replace('vrc.synthesized_kernel,',
                                                'vrc.gather_proven, vrc.synthesized_kernel,'),
                            encoding='utf-8')
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode != 0 and 'unassigned full gather kernel' in result.stderr


if __name__ == '__main__':
    main(sys.argv[1])
