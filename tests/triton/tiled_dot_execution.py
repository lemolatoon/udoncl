"""Prove and draw masked Triton matmul tiles using both logical grid layouts."""

import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

from dot_execution import matrix
from fragment_execution import run as execute


def check_variant(compiler, optimizer, runner, output, variant, dimensions, inner, a_stride, b_stride):
    output.mkdir(parents=True)
    fixtures = Path(__file__).resolve().parent
    kernel = 'tiled_dot_loop_kernel' if variant == 'loop' else 'tiled_dot_kernel'
    rows, columns = 13, 21
    words = rows * columns
    shapes = ((rows, inner), (inner, columns), (rows, columns))
    strides = ((a_stride, 1), (1, b_stride), (23, 1))
    sizes = [1 + sum((extent - 1) * stride for extent, stride in zip(shape, step))
             for shape, step in zip(shapes, strides)]
    layouts = list(zip(shapes, strides, sizes))
    a = [[(2 * r - k) / 32 for k in range(inner)] for r in range(rows)]
    b = [[(k + 5 * c - 3) / 64 for c in range(columns)] for k in range(inner)]
    c = [[(r - 3 * c) / 16 for c in range(columns)] for r in range(rows)]
    input_files = [output / f'input-{index}.bin' for index in range(3)]
    for path, (shape, strides, capacity), values in zip(input_files, layouts, (a, b, c)):
        path.write_bytes(matrix(shape, strides, capacity, values))
    expected = [math.fsum([c[r][col], *(a[r][k] * b[k][col] for k in range(inner))])
                for r in range(rows) for col in range(columns)]

    geometry = output / 'device.json'
    geometry.write_text(json.dumps({
        'schema_version': 1, 'profile': 'gather-f32', 'kernel': kernel,
        'kernel_id': 1000, 'words': words, 'global_size': [words, 1, 1],
        'local_size': [1, 1, 1], 'global_offset': [0, 0, 0], 'input_words': sizes,
    }), encoding='utf-8')
    vertex = output / 'fullscreen.hlsl'
    vertex.write_text(
        'float4 vert(uint id : SV_VertexID) : SV_Position { '
        'return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1); }\n',
        encoding='utf-8',
    )
    environment = dict(os.environ, UDONCL_NATIVE_RESIDENT='1',
                       UDONCL_NATIVE_SHADER_CACHE=str(output / 'shaders'))
    if sys.platform != 'win32':
        icds = list(Path('/usr/share/vulkan/icd.d').glob('lvp_icd*.json'))
        assert icds, 'install mesa-vulkan-drivers and libvulkan-dev'
        environment['VK_DRIVER_FILES'] = environment['VK_ICD_FILENAMES'] = str(icds[0])

    fixture = fixtures / f'dot_tiled_{variant}.ttir'
    capacities = ','.join(map(str, [*sizes, words]))
    options = f'--vrc-lower-triton-to-gather=buffer-sizes={capacities} program-grid={dimensions}'
    metadata = output / f'launch-{variant}.json'
    metadata.write_text(json.dumps({
        'schema_version': 1, 'kernel': kernel, 'num_warps': 4,
        'grid': dimensions.split(','),
        'arguments': [{'name': name, 'type': '*fp32'} for name in ('a', 'b', 'c', 'out')],
    }), encoding='utf-8')
    carrier = output / f'device-{variant}.mlir'
    if dimensions == '2,2,1':
        package_driver = fixtures.parents[1] / 'cmake/UdonCLLowerTriton.cmake'
        raw = output / 'device-before-canonicalization.mlir'
        execute([
            'cmake', f'-DUDONCL_TRITON_OPT={optimizer}', f'-DUDONCL_TRITON_TTIR={fixture}',
            f'-DUDONCL_TRITON_LAUNCH={metadata}', f'-DUDONCL_TRITON_BUFFER_SIZES={capacities}',
            f'-DUDONCL_TRITON_DEVICE={raw}', '-P', package_driver,
        ])
        execute([optimizer, raw, '--canonicalize', '-o', carrier])
    else:
        execute([optimizer, fixture, options, '--canonicalize', '-o', carrier])
    proved = execute([optimizer, carrier, '--vrc-prove-synthesized-gather-kernels']).stdout
    assert 'vrc.gather_proven' in proved, proved
    assert 'scf.if' in proved and 'scf.while' in proved, proved
    assert f'vrc.triton_program_grid = array<i32: {dimensions.replace(",", ", ")}>' in proved, proved
    # The two invariant input address multiplications stay outside the tiled K loop.
    loop = proved[proved.index('scf.while'):]
    assert 'arith.muli' not in loop, proved

    launcher = output / f'launcher-{variant}.mlir'
    execute([compiler, '--emit-user-kernel-launcher', metadata, '--user-device-mlir',
             carrier, '-o', launcher])
    assert f'llvm.func @{kernel}_launch' in launcher.read_text(encoding='utf-8')

    original = fixture.read_text(encoding='utf-8')
    invalid_cases = []
    if variant == 'flat':
        invalid_cases = [
            (original.replace('arith.remsi', 'arith.divsi'), 'writes an output tile more than once'),
            (re.sub(r'(tt.store %\d+, %\d+), %\d+', r'\1', original), 'store mask'),
            (original.replace('dense<0.000000e+00>', 'dense<1.000000e+00>'), 'positive FP32 zero'),
        ]
    if variant == 'loop':
        assert '32 : i32' in proved and '19 : i32' in proved, proved
        initial = re.search(r'iter_args\(%arg\d+ = (%\d+)\)', original).group(1)
        bypass = re.sub(r'(tt.dot %\d+, %\d+, )%arg\d+', lambda term: term.group(1) + initial,
                        original)
        overlap = re.sub(r'(arith.muli %arg\d+, )%c16_i32', r'\1%c8_i32', original)
        invalid_cases = [
            (bypass, 'must yield the contraction of its carried accumulator'),
            (overlap, 'consistent matrix view'),
            (original.replace('dense<19>', 'dense<15>'), 'partial inner tile in the last loop iteration'),
        ]
    for invalid, diagnostic in invalid_cases:
        path = output / 'invalid.ttir'
        path.write_text(invalid, encoding='utf-8')
        rejected = execute([optimizer, path, options], expected=1)
        assert diagnostic in rejected.stderr, rejected.stderr

    bundle = output / f'bundle-{variant}'
    execute([compiler, '--emit-native-device-bundle', geometry, '--device-mlir', carrier,
             '-o', bundle])
    fragment = bundle / 'kernels/kernel_1000.hlsl'
    destination = output / f'result-{variant}.bin'
    commands = [
        f'vertex {vertex.as_posix()}',
        f'fused {kernel} {fragment.as_posix()} {words} {words} 1 3 0 {max(sizes)} 1 '
        + ','.join(map(str, sizes)),
        f'buffer 4 {words}',
    ]
    for handle, (path, (_, _, capacity)) in enumerate(zip(input_files, layouts), 1):
        commands.extend((f'buffer {handle} {capacity}',
                         f'load {handle} {4 * capacity} {path.as_posix()}'))
    commands.extend(('fill 4 ffffffff', f'dispatch {kernel} 4 1 2 3 4',
                     f'save 4 {words} {destination.as_posix()}'))
    trace = output / f'dot-{variant}.trace'
    trace.write_text('\n'.join(commands) + '\n', encoding='utf-8')
    result = execute([runner, trace], env=environment)
    assert 'draws=1 ' in result.stdout, result.stdout
    actual = struct.unpack(f'<{words}f', destination.read_bytes())
    assert list(actual) == expected, (variant, actual, expected)



def main():
    compiler, optimizer, runner, output = (Path(value).resolve() for value in sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='draw-', dir=output))
    for variant, dimensions, inner, a_stride, b_stride in (
        ('2d', '2,2,1', 11, 17, 15),
        ('flat', '4,1,1', 11, 17, 15),
        ('loop', '2,2,1', 19, 23, 23),
    ):
        check_variant(compiler, optimizer, runner, output / variant,
                      variant, dimensions, inner, a_stride, b_stride)


if __name__ == '__main__':
    main()
