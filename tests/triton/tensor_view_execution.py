"""Fuse a real Triton transpose and an equivalent standard Linalg graph."""

import json
import os
from pathlib import Path
import struct
import sys
import tempfile

from indirect_gather_execution import run


STANDARD = '''module {
  func.func @transposed_affine(%input: tensor<4x8xf32>) -> tensor<8x4xf32> {
    %out0 = tensor.empty() : tensor<8x4xf32>
    %transpose = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%input : tensor<4x8xf32>) outs(%out0 : tensor<8x4xf32>) {
    ^bb0(%lane: f32, %unused: f32):
      linalg.yield %lane : f32
    } -> tensor<8x4xf32>
    %out1 = tensor.empty() : tensor<8x4xf32>
    %affine = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%transpose : tensor<8x4xf32>) outs(%out1 : tensor<8x4xf32>) {
    ^bb0(%lane: f32, %unused: f32):
      %two = arith.constant 2.0 : f32
      %one = arith.constant 1.0 : f32
      %scaled = arith.mulf %lane, %two : f32
      %biased = arith.addf %scaled, %one : f32
      linalg.yield %biased : f32
    } -> tensor<8x4xf32>
    func.return %affine : tensor<8x4xf32>
  }
}
'''


def check_draw(compiler, runner, output, device):
    config = output / 'device.json'
    config.write_text(json.dumps({
        'schema_version': 1, 'profile': 'gather-f32', 'kernel': 'transposed_affine',
        'kernel_id': 1000, 'words': 32, 'global_size': [32, 1, 1],
        'local_size': [1, 1, 1], 'global_offset': [0, 0, 0], 'input_words': [32],
    }), encoding='utf-8')
    bundle = output / device.stem
    run([compiler, '--emit-native-device-bundle', config, '--device-mlir', device, '-o', bundle])
    fragment = bundle / 'kernels/kernel_1000.hlsl'
    vertex = output / 'fullscreen.hlsl'
    vertex.write_text(
        'float4 vert(uint id : SV_VertexID) : SV_Position { '
        'return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1); }\n',
        encoding='utf-8',
    )
    data = output / 'input.bin'
    selected = output / 'output.bin'
    data.write_bytes(struct.pack('<32f', *range(32)))
    trace = output / 'tensor-view.trace'
    trace.write_text('\n'.join((
        f'vertex {vertex.as_posix()}',
        f'fused transposed_affine {fragment.as_posix()} 32 32 1 1 0 32 1 32',
        'buffer 1 32', 'buffer 2 32', f'load 1 128 {data.as_posix()}',
        'dispatch transposed_affine 2 1 2', f'save 2 32 {selected.as_posix()}',
    )) + '\n', encoding='utf-8')
    env = dict(os.environ, UDONCL_NATIVE_RESIDENT='1',
               UDONCL_NATIVE_SHADER_CACHE=str(output / 'shaders'))
    if sys.platform != 'win32':
        icds = list(Path('/usr/share/vulkan/icd.d').glob('lvp_icd*.json'))
        assert icds, 'install mesa-vulkan-drivers and libvulkan-dev'
        env['VK_DRIVER_FILES'] = env['VK_ICD_FILENAMES'] = str(icds[0])
    run([runner, trace], env=env)
    expected = tuple(2 * (row * 8 + column) + 1 for column in range(8) for row in range(4))
    assert struct.unpack('<32f', selected.read_bytes()) == expected


def main():
    compiler, optimizer, runner, root = (Path(value) for value in sys.argv[1:])
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.resolve()) as scratch:
        output = Path(scratch)
        ttir = Path(__file__).with_name('tensor_view.ttir')
        triton_device = output / 'triton.mlir'
        standard = output / 'standard.mlir'
        standard.write_text(STANDARD, encoding='utf-8')
        standard_device = output / 'linalg.mlir'
        lower_triton = '--vrc-lower-triton-to-gather=buffer-sizes=32,32 program-grid=1,1,1'
        run([optimizer, ttir, lower_triton, '-o', triton_device])
        run([optimizer, standard, '--vrc-lower-linalg-gather', '-o', standard_device])
        metadata = output / 'launch.json'
        metadata.write_text(json.dumps({
            'schema_version': 1, 'kernel': 'transposed_affine', 'grid': ['1', '1', '1'],
            'arguments': [{'name': name, 'type': '*fp32'} for name in ('source', 'output')],
        }), encoding='utf-8')
        launcher = output / 'launcher.mlir'
        run([compiler, '--emit-user-kernel-launcher', metadata, '--user-device-mlir',
             triton_device, '-o', launcher])
        assert 'llvm.func @transposed_affine_launch' in launcher.read_text(encoding='utf-8')
        for device in (triton_device, standard_device):
            proof = run([optimizer, device, '--vrc-prove-synthesized-gather-kernels']).stdout
            assert proof.count('gpu.func ') == proof.count('memref.load ') == proof.count('memref.store ') == 1
            assert 'arith.mulf' in proof and 'arith.addf' in proof
            check_draw(compiler, runner, output, device)

        wrong_grid = lower_triton.replace('1,1,1', '2,1,1')
        assert 'one Triton program' in run([optimizer, ttir, wrong_grid], expected=1).stderr
        bad = output / 'non-bijective.ttir'
        bad.write_text(ttir.read_text(encoding='utf-8').replace('dense<4>', 'dense<2>', 1),
                       encoding='utf-8')
        assert 'dense row-major' in run([optimizer, bad, lower_triton], expected=1).stderr


if __name__ == '__main__':
    main()
