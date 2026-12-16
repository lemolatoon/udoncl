"""Lower upstream Triton TTIR and prove its UdonCL gather kernels."""

from pathlib import Path
import subprocess
import sys
import tempfile


def check(optimizer, source, buffers, grid, *required):
    command = [
        optimizer, str(source),
        f'--vrc-lower-triton-to-gather=buffer-sizes={buffers} program-grid={grid}',
        '--canonicalize', '--vrc-prove-synthesized-gather-kernels',
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for text in required:
        assert text in result.stdout, (text, result.stdout)
    assert 'tt.' not in result.stdout, result.stdout
    assert 'vrc.gather_proven' in result.stdout, result.stdout


def main():
    optimizer = sys.argv[1]
    directory = Path(__file__).resolve().parent
    check(optimizer, directory / 'lfm2_argmax.ttir', '65536,1', '1,1,1',
          'gpu.func @lfm2_argmax_triton', 'memref<65536xf32>', 'memref<1xi32>',
          'scf.while', 'arith.cmpf ogt', 'memref.store')

    vector = Path(sys.argv[2]) if len(sys.argv) == 3 else directory / 'vector_add.ttir'
    for words, programs in ((259, 2), (512, 2)):
        check(optimizer, vector, ','.join([str(words)] * 3), f'{programs},1,1',
              'gpu.func @add_kernel', f'memref<{words}xf32>',
              f'known_grid_size = array<i32: {words}, 1, 1>', 'arith.addf', 'scf.if')

    transpose = directory / "layout_transpose.ttir"
    check(optimizer, transpose, "2048,2048", "64,1,1",
          "arith.divui", "arith.remui", "memref.load")
    transpose_source = transpose.read_text(encoding="utf-8")
    for invalid_address in (
        transpose_source.replace("dense<32> :", "dense<0> :"),
        transpose_source.replace("dense<32> :", "dense<-32> :"),
        transpose_source.replace(
            "%5 = arith.remsi %4,",
            "%negative = arith.subi %2, %4 : tensor<32xi32>\n"
            "    %5 = arith.remsi %negative,",
        ),
        transpose_source.replace(
            "%5 = arith.remsi %4,",
            "%limit = arith.constant dense<2147483647> : tensor<32xi32>\n"
            "    %wrapped = arith.addi %4, %limit : tensor<32xi32>\n"
            "    %5 = arith.remsi %wrapped,",
        ),
    ):
        assert invalid_address != transpose_source
        rejected = subprocess.run(
            [optimizer, "--vrc-lower-triton-to-gather=buffer-sizes=2048,2048 "
                        "program-grid=64,1,1", "-"],
            input=invalid_address, capture_output=True, text=True,
        )
        assert rejected.returncode != 0, rejected.stdout
        assert "requires a nonnegative logical index and positive constant divisor" in rejected.stderr

    invalid_grid = subprocess.run(
        [optimizer, str(vector),
         '--vrc-lower-triton-to-gather=buffer-sizes=259,259,259 program-grid=1,1,1'],
        capture_output=True, text=True,
    )
    assert invalid_grid.returncode != 0 and 'program-grid' in invalid_grid.stderr

    with tempfile.TemporaryDirectory() as tmp:
        invalid = Path(tmp) / 'noncontiguous.ttir'
        invalid.write_text(vector.read_text(encoding='utf-8').replace(
            'tt.addptr %13, %4', 'tt.addptr %13, %2'), encoding='utf-8')
        result = subprocess.run(
            [optimizer, str(invalid),
             '--vrc-lower-triton-to-gather=buffer-sizes=259,259,259 program-grid=2,1,1'],
            capture_output=True, text=True,
        )
        assert result.returncode != 0 and 'contiguous or reversed output' in result.stderr


if __name__ == '__main__':
    main()
