"""Check indirect load bounds and an invertible store in real Triton TTIR."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys


def run(command, *, expected=0, env=None):
    result = subprocess.run([str(part) for part in command], capture_output=True,
                            text=True, timeout=300, env=env)
    assert result.returncode == expected, (command, result.stdout, result.stderr)
    return result


def main():
    compiler, optimizer, runner, output = (Path(value) for value in sys.argv[1:])
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    nested = output / 'nested.ttir'
    nested_source = '''module {
  tt.func public @nested(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>) {
    %delta = arith.constant -2147483648 : i32
    %first = tt.addptr %input, %delta : !tt.ptr<f32>, i32
    %address = tt.addptr %first, %delta : !tt.ptr<f32>, i32
    %value = tt.load %address : !tt.ptr<f32>
    tt.store %output, %value : !tt.ptr<f32>
    tt.return
  }
}
'''
    nested.write_text(nested_source, encoding='utf-8')
    nested_lowering = '--vrc-lower-triton-to-gather=buffer-sizes=3,1 program-grid=1,1,1'
    result = run([optimizer, nested, nested_lowering], expected=1)
    assert 'nested Triton pointer offset does not have a provably bounded' in result.stderr, result.stderr
    nested.write_text(nested_source.replace('-2147483648', '1'), encoding='utf-8')
    run([optimizer, nested, nested_lowering, '--vrc-prove-synthesized-gather-kernels'])

    kernel = 'guarded_indirect_gather'
    source = Path(__file__).with_name('indirect_gather.ttir')
    lowering = '--vrc-lower-triton-to-gather=buffer-sizes=16,32,32 program-grid=2,1,1'
    device = output / 'device.mlir'
    run([optimizer, source, lowering, '-o', device])

    unguarded = output / 'unguarded.ttir'
    unguarded.write_text(source.read_text().replace('tt.load %12, %10, %cst_0', 'tt.load %12'))
    result = run([optimizer, unguarded, lowering, '--vrc-prove-synthesized-gather-kernels'], expected=1)
    assert 'load index for argument 0 has no proven range' in result.stderr, result.stderr

    colliding = output / 'colliding.ttir'
    colliding.write_text(source.read_text().replace('arith.subi %cst, %4', 'arith.andi %cst_2, %4'))
    result = run([optimizer, colliding, lowering], expected=1)
    assert 'output store' in result.stderr, result.stderr

    config = output / 'device.json'
    config.write_text(json.dumps({
        'schema_version': 1, 'profile': 'gather-f32', 'kernel': kernel,
        'kernel_id': 1000, 'words': 32, 'global_size': [32, 1, 1],
        'local_size': [1, 1, 1], 'global_offset': [0, 0, 0], 'input_words': [16, 32],
    }), encoding='utf-8')
    bundle = output / 'bundle'
    run([compiler, '--emit-native-device-bundle', config, '--device-mlir', device, '-o', bundle])
    fragment = bundle / 'kernels/kernel_1000.hlsl'
    vertex = output / 'fullscreen.hlsl'
    vertex.write_text(
        'float4 vert(uint id : SV_VertexID) : SV_Position { '
        'return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1); }\n',
        encoding='utf-8',
    )
    samples = tuple(range(100, 116))
    indices = (0, 15, -1, 30, 1, 1, 2, 14, 16, 0, 4, -2, 13, 7, 5, 11) * 2
    data = output / 'data.bin'
    ids = output / 'indices.bin'
    selected = output / 'selected.bin'
    data.write_bytes(struct.pack('<16f', *samples))
    ids.write_bytes(struct.pack('<32i', *indices))
    trace = output / 'gather.trace'
    trace.write_text('\n'.join((
        f'vertex {vertex.as_posix()}',
        f'fused {kernel} {fragment.as_posix()} 32 32 1 2 0 32 1 16,32',
        'buffer 1 16', 'buffer 2 32', 'buffer 3 32',
        f'load 1 64 {data.as_posix()}', f'load 2 128 {ids.as_posix()}',
        f'dispatch {kernel} 3 1 2 3', f'save 3 32 {selected.as_posix()}',
    )) + '\n', encoding='utf-8')
    env = dict(os.environ, UDONCL_NATIVE_RESIDENT='1',
               UDONCL_NATIVE_SHADER_CACHE=str(output / 'shaders'))
    if sys.platform != 'win32':
        icds = list(Path('/usr/share/vulkan/icd.d').glob('lvp_icd*.json'))
        assert icds, 'install mesa-vulkan-drivers and libvulkan-dev'
        env['VK_DRIVER_FILES'] = env['VK_ICD_FILENAMES'] = str(icds[0])
    run([runner, trace], env=env)
    expected = tuple(samples[index] if 0 <= index < len(samples) else -7.0
                     for index in reversed(indices))
    assert struct.unpack('<32f', selected.read_bytes()) == expected


if __name__ == '__main__':
    main()
