"""Execute the masked Triton kernel from cuda_reference.py on UdonCL."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys


def run(command, **options):
    result = subprocess.run([str(part) for part in command], capture_output=True,
                            text=True, timeout=300, **options)
    assert result.returncode == 0, (command, result.stdout, result.stderr)
    return result.stdout


def main():
    compiler, optimizer, runner, output = (Path(value) for value in sys.argv[1:])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    words = 512
    kernel = 'add_masked_kernel'
    source = Path(__file__).with_name('masked_vector_add.ttir')
    device = output / 'device.mlir'
    run([optimizer, source, '--vrc-lower-triton-to-gather=buffer-sizes=512,512,512 program-grid=2,1,1',
         '-o', device])
    geometry = output / 'device.json'
    geometry.write_text(json.dumps({
        'schema_version': 1,
        'profile': 'gather-f32',
        'kernel': kernel,
        'kernel_id': 1000,
        'words': words,
        'global_size': [words, 1, 1],
        'local_size': [1, 1, 1],
        'global_offset': [0, 0, 0],
        'input_words': [words, words],
    }), encoding='utf-8')
    bundle = output / 'bundle'
    run([compiler, '--emit-native-device-bundle', geometry, '--device-mlir', device, '-o', bundle])
    fragment = bundle / 'kernels/kernel_1000.hlsl'
    vertex = output / 'fullscreen.hlsl'
    vertex.write_text(
        'float4 vert(uint id : SV_VertexID) : SV_Position { '
        'return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1); }\n',
        encoding='utf-8',
    )

    first = output / 'first.bin'
    second = output / 'second.bin'
    first.write_bytes(struct.pack(f'<{words}f', *range(words)))
    second.write_bytes(struct.pack(f'<{words}f', *(2 * index for index in range(words))))
    sentinel = -1111.0
    sentinel_bits = struct.unpack('<I', struct.pack('<f', sentinel))[0]
    counts = (1, 259, 512)
    trace = output / 'masked.trace'
    commands = [
        f'vertex {vertex.as_posix()}',
        f'fused {kernel} {fragment.as_posix()} {words} {words} 1 2 1',
        f'buffer 1 {words}', f'buffer 2 {words}', f'buffer 3 {words}',
        f'load 1 {4 * words} {first.as_posix()}',
        f'load 2 {4 * words} {second.as_posix()}',
    ]
    for count in counts:
        commands.extend((f'fill 3 {sentinel_bits:08x}',
                         f'dispatch {kernel} 4 1 2 3 {count:x}',
                         f'save 3 {words} {(output / f"out-{count}.bin").as_posix()}'))
    trace.write_text('\n'.join(commands) + '\n', encoding='utf-8')
    environment = dict(os.environ, UDONCL_NATIVE_RESIDENT='1',
                       UDONCL_NATIVE_SHADER_CACHE=str(output / 'shaders'))
    if sys.platform != 'win32':
        icds = list(Path('/usr/share/vulkan/icd.d').glob('lvp_icd*.json'))
        assert icds, 'install mesa-vulkan-drivers and libvulkan-dev'
        environment['VK_DRIVER_FILES'] = environment['VK_ICD_FILENAMES'] = str(icds[0])
    summary = run([runner, trace], env=environment)
    assert 'draws=3 ' in summary, summary
    for count in counts:
        actual = struct.unpack(f'<{words}f', (output / f'out-{count}.bin').read_bytes())
        for index, word in enumerate(actual):
            expected = sentinel
            if index < count and (index & 7) != 2:
                expected = (7 if (index & 3) == 1 else index) + 2 * index
            assert word == expected, (count, index, word, expected)


if __name__ == '__main__':
    main()
