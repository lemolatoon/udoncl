"""Lower, prove and execute real upstream TTIR row reductions."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def execute(command, *, expected=0, **kwargs):
    result = subprocess.run([str(part) for part in command], capture_output=True,
                            text=True, timeout=300, **kwargs)
    assert result.returncode == expected, (command, result.stdout, result.stderr)
    return result


def check_kernel(compiler, optimizer, runner, output, kernel, values, rows, cases):
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name(kernel + '.ttir')
    words = len(values)
    lowering = f'--vrc-lower-triton-to-gather=buffer-sizes={words},{rows} program-grid={rows},1,1'
    device = output / 'device.mlir'
    execute([optimizer, source, lowering, '--canonicalize', '-o', device])
    assembly = device.read_text(encoding='utf-8')
    assert 'scf.while' in assembly and 'arith.addf' in assembly, assembly
    if cases[0][0] is not None:
        assert 'scf.if' in assembly and '7.000000e+00' in assembly, assembly
        assert 'max = 259 : i32' in assembly, assembly
    else:
        assert 'arith.mulf' in assembly, assembly
    proven = execute([optimizer, device, '--vrc-prove-synthesized-gather-kernels'])
    assert 'vrc.gather_proven' in proven.stdout, proven.stdout
    invalid = output / 'invalid-combiner.ttir'
    invalid.write_text(source.read_text(encoding='utf-8').replace('arith.addf', 'arith.maximumf'),
                       encoding='utf-8')
    rejected = execute([optimizer, invalid, lowering], expected=1)
    assert 'requires plain FP32 addition' in rejected.stderr, rejected.stderr
    invalid_grid = lowering.replace(f'program-grid={rows}', 'program-grid=1')
    rejected = execute([optimizer, source, invalid_grid], expected=1)
    assert 'program-grid' in rejected.stderr, rejected.stderr
    if cases[0][0] is None:
        small = lowering.replace(f'buffer-sizes={words}', f'buffer-sizes={words - 1}')
        rejected = execute([optimizer, source, small], expected=1)
        assert 'capacity for every lane' in rejected.stderr, rejected.stderr

    geometry = output / 'device.json'
    geometry.write_text(json.dumps({
        'schema_version': 1, 'profile': 'gather-f32', 'kernel': kernel,
        'kernel_id': 1000, 'words': rows, 'global_size': [rows, 1, 1],
        'local_size': [1, 1, 1], 'global_offset': [0, 0, 0], 'input_words': [words],
    }), encoding='utf-8')
    bundle = output / 'bundle'
    execute([compiler, '--emit-native-device-bundle', geometry, '--device-mlir', device,
             '-o', bundle])
    fragment = bundle / 'kernels/kernel_1000.hlsl'
    vertex = output / 'fullscreen.hlsl'
    vertex.write_text(
        'float4 vert(uint id : SV_VertexID) : SV_Position { '
        'return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1); }\n',
        encoding='utf-8',
    )
    input_data = output / 'input.bin'
    input_data.write_bytes(struct.pack(f'<{words}f', *values))
    trace = output / 'native.trace'
    commands = [
        f'vertex {vertex.as_posix()}',
        f'fused {kernel} {fragment.as_posix()} {rows} {rows} 1 1 '
        f'{int(cases[0][0] is not None)} {words} 1 {words}',
        f'buffer 1 {words}', f'buffer 2 {rows}',
        f'load 1 {4 * words} {input_data.as_posix()}',
    ]
    for index, (count, _) in enumerate(cases):
        arguments = '2 1 2' if count is None else f'3 1 2 {count:x}'
        commands.extend((f'fill 2 ffffffff', f'dispatch {kernel} {arguments}',
                         f'save 2 {rows} {(output / f"out-{index}.bin").as_posix()}'))
    trace.write_text('\n'.join(commands) + '\n', encoding='utf-8')
    environment = dict(os.environ, UDONCL_NATIVE_RESIDENT='1',
                       UDONCL_NATIVE_SHADER_CACHE=str(output / 'shaders'))
    if sys.platform != 'win32':
        icds = list(Path('/usr/share/vulkan/icd.d').glob('lvp_icd*.json'))
        assert icds, 'install mesa-vulkan-drivers and libvulkan-dev'
        environment['VK_DRIVER_FILES'] = environment['VK_ICD_FILENAMES'] = str(icds[0])
    result = execute([runner, trace], env=environment)
    assert f'draws={len(cases)} ' in result.stdout, result.stdout
    for index, (_, expected) in enumerate(cases):
        actual = struct.unpack(f'<{rows}f', (output / f'out-{index}.bin').read_bytes())
        assert list(actual) == expected, (kernel, index, actual, expected)


def main():
    compiler, optimizer, runner, output = (Path(value).resolve() for value in sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        check_rows(compiler, optimizer, runner, Path(scratch))


def check_rows(compiler, optimizer, runner, output):
    values = [1000 * row + column for row in range(3) for column in range(259)]
    cases = [(count, [sum(values[row * 259:row * 259 + count]) + (512 - count) * 7
                      for row in range(3)]) for count in (0, 1, 258, 259)]
    check_kernel(compiler, optimizer, runner, output / 'sum', 'row_sum_kernel', values, 3, cases)
    values = [(index % 37) - 18 for index in range(32 * 64)]
    sums = [sum(value * value for value in values[row * 64:(row + 1) * 64])
            for row in range(32)]
    check_kernel(compiler, optimizer, runner, output / 'square', 'row_square_sum_kernel',
                 values, 32, [(None, sums)])


if __name__ == '__main__':
    main()
