"""Check an IEEE TTIR contraction on the native UdonCL fragment renderer."""

import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile

from fragment_execution import run as execute


def matrix(shape, strides, capacity, values):
    physical = [-8192.0] * capacity
    for row in range(shape[0]):
        for column in range(shape[1]):
            physical[row * strides[0] + column * strides[1]] = values[row][column]
    return struct.pack(f'<{capacity}f', *physical)


def main():
    compiler, optimizer, runner, output = (Path(value).resolve() for value in sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='draw-', dir=output))
    fixtures = Path(__file__).resolve().parent
    source = fixtures / 'dot_ieee.ttir'
    bounds = '148,173,163,128'
    lowering = f'--vrc-lower-triton-to-gather=buffer-sizes={bounds} program-grid=1,1,1'
    carrier = output / 'dot.mlir'
    execute([optimizer, source, lowering, '--canonicalize', '-o', carrier])
    proved = execute([optimizer, carrier, '--vrc-prove-synthesized-gather-kernels']).stdout
    for marker in ('vrc.gather_proven', 'scf.while', 'arith.mulf', 'arith.addf',
                   'known_grid_size = array<i32: 128, 1, 1>',
                   'vrc.triton_program_grid = array<i32: 1, 1, 1>'):
        assert marker in proved, (marker, proved)
    default = execute([
        optimizer, fixtures / 'dot_default.ttir',
        '--vrc-lower-triton-to-gather=buffer-sizes=256,128,128 program-grid=1,1,1',
        '--canonicalize', '--vrc-prove-synthesized-gather-kernels',
    ]).stdout
    assert 'gpu.func @dot_default_kernel' in default and 'vrc.gather_proven' in default, default
    assert '0.000000e+00 : f32' in default and default.count('memref.load') == 2, default
    invalid_output = output / 'overlapping_output.ttir'
    invalid_output.write_text(source.read_text(encoding='utf-8').replace('dense<16>', 'dense<15>'),
                              encoding='utf-8')
    overflow = output / 'overflow.ttir'
    overflow.write_text(source.read_text(encoding='utf-8').replace('dense<19>', 'dense<2147483647>'),
                        encoding='utf-8')
    for ttir, options, diagnostic in (
        (fixtures / 'dot_tf32.ttir', lowering, 'input_precision="ieee"'),
        (source, lowering.replace(bounds, '148,172,163,128'), 'exceeds its input buffer capacity'),
        (source, lowering.replace('program-grid=1,1,1', 'program-grid=2,1,1'), 'program-grid'),
        (invalid_output, lowering, 'dense row-major store'),
        (overflow, lowering, 'requires affine addressing'),
    ):
        rejected = execute([optimizer, ttir, options], expected=1)
        assert diagnostic in rejected.stderr, rejected.stderr

    kernel, rows, columns, inner = 'dot_kernel', 8, 16, 8
    words = rows * columns
    geometry = output / 'dot.json'
    geometry.write_text(json.dumps({
        'schema_version': 1, 'profile': 'gather-f32', 'kernel': kernel,
        'kernel_id': 1000, 'words': words, 'global_size': [words, 1, 1],
        'local_size': [1, 1, 1], 'global_offset': [0, 0, 0], 'input_words': [148, 173, 163],
    }), encoding='utf-8')
    bundle = output / 'bundle'
    execute([compiler, '--emit-native-device-bundle', geometry, '--device-mlir', carrier,
             '-o', bundle])
    fragment = bundle / 'kernels/kernel_1000.hlsl'
    vertex = output / 'fullscreen.hlsl'
    vertex.write_text(
        'float4 vert(uint id : SV_VertexID) : SV_Position { '
        'return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1); }\n',
        encoding='utf-8',
    )
    layout = (((rows, inner), (19, 2), 148), ((inner, columns), (1, 11), 173),
              ((rows, columns), (21, 1), 163))
    inputs = [output / f'input-{index}.bin' for index in range(len(layout))]
    # The dyadic differences fall below TF32 input precision. The nonuniform C
    # matrix and poisoned padding also catch missing accumulation and layout bugs.
    a = [[1.0 + (3 * row + k + 1) / 4096 for k in range(inner)] for row in range(rows)]
    b = [[0.5 + (2 * k - col - 1) / 4096 for col in range(columns)] for k in range(inner)]
    c = [[(3 * row - 5 * col + 2) / 128 for col in range(columns)] for row in range(rows)]
    for path, (shape, strides, capacity), values in zip(inputs, layout, (a, b, c)):
        path.write_bytes(matrix(shape, strides, capacity, values))
    trace = output / 'dot.trace'
    result = output / 'result.bin'
    commands = [
        f'vertex {vertex.as_posix()}',
        f'fused {kernel} {fragment.as_posix()} {words} {words} 1 3 0 173 1 148,173,163',
        f'buffer 4 {words}',
    ]
    for handle, (input_path, (_, _, capacity)) in enumerate(zip(inputs, layout), 1):
        commands.extend((f'buffer {handle} {capacity}',
                         f'load {handle} {4 * capacity} {input_path.as_posix()}'))
    commands.extend(('fill 4 ffffffff', f'dispatch {kernel} 4 1 2 3 4',
                     f'save 4 {words} {result.as_posix()}'))
    denormal_result = None
    if sys.platform == 'win32':
        # D3D11 flushes the subnormal A operands. With gradual underflow the
        # same full-width FP32 contraction would return 8 * 2**-7 = 0.0625.
        for handle, ((shape, strides, capacity), value) in enumerate(
            zip(layout, (2.0**-127, 2.0**120, 0.0)), 1,
        ):
            edge = output / f'denormal-input-{handle}.bin'
            edge.write_bytes(matrix(shape, strides, capacity, [[value] * shape[1]] * shape[0]))
            commands.append(f'load {handle} {4 * capacity} {edge.as_posix()}')
        denormal_result = output / 'denormal-result.bin'
        commands.extend(('fill 4 ffffffff', f'dispatch {kernel} 4 1 2 3 4',
                         f'save 4 {words} {denormal_result.as_posix()}'))
    trace.write_text('\n'.join(commands) + '\n', encoding='utf-8')
    environment = dict(os.environ, UDONCL_NATIVE_RESIDENT='1',
                       UDONCL_NATIVE_SHADER_CACHE=str(output / 'shaders'))
    if sys.platform != 'win32':
        icds = list(Path('/usr/share/vulkan/icd.d').glob('lvp_icd*.json'))
        assert icds, 'install mesa-vulkan-drivers and libvulkan-dev'
        environment['VK_DRIVER_FILES'] = environment['VK_ICD_FILENAMES'] = str(icds[0])
    actual = execute([runner, trace], env=environment).stdout
    draws = 2 if denormal_result else 1
    assert f'draws={draws} ' in actual, actual
    if denormal_result:
        assert struct.unpack(f'<{words}f', denormal_result.read_bytes()) == (0.0,) * words
    values = struct.unpack(f'<{words}f', result.read_bytes())
    for index, value in enumerate(values):
        row, col = divmod(index, columns)
        expected = math.fsum([c[row][col], *(a[row][k] * b[k][col] for k in range(inner))])
        assert math.isclose(value, expected, abs_tol=2e-6, rel_tol=0), (row, col, value, expected)


if __name__ == '__main__':
    main()
