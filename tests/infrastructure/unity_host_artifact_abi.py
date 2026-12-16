"""Verify exported Unity package slots, transfer parameters and static data."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from unity_artifact import compile_unity_artifact


compiler, workspace = sys.argv[1:]
workspace = Path(workspace).resolve()
workspace.mkdir(parents=True, exist_ok=True)
fixtures = Path(__file__).with_name("fixtures")


def export_unity_artifact(artifact, *arguments):
    result = compile_unity_artifact(compiler, artifact, *arguments)
    assert result.returncode == 0, (result.args, result.stdout, result.stderr)


with TemporaryDirectory(prefix="unity-host-abi-", dir=workspace) as scratch:
    output = Path(scratch)
    copy_artifact = output / 'unity-buffer-copy'
    copy_host = fixtures / 'unity_buffer_copy.mlir'
    # The Host MLIR names its program, export and assigned buffers; no config.
    export_unity_artifact(copy_artifact, '--host-mlir', copy_host)
    copy_manifest = json.loads((copy_artifact / 'manifest.json').read_text())
    assert copy_manifest['artifact_stage'] == 'unity-udoncl-library'
    assert copy_manifest['program']['buffer_copy_shader'] == 'buffer-copy.shader'
    assert copy_manifest['program']['buffer_copy_program_slot'] is True
    assert copy_manifest['program']['buffer_pool_slot'] == '__udoncl_buffer_pool'
    assert [buffer['logical_bytes'] for buffer in copy_manifest['device']['buffers']] == [4, 4]
    copy_assembly = (copy_artifact / 'host.uasm').read_text()
    for expected in [
        '.export CopyFull',
        '.export __udoncl_buffer_pool',
        '__udoncl_buffer_pool: %UnityEngineRenderTextureArray, null',
        '.export __udoncl_buffer_copy_material',
    ]:
        assert expected in copy_assembly, (expected, copy_assembly)
    assert (copy_artifact / 'buffer-copy.shader').is_file()
    assert '_VRC_TransferDelta' not in copy_assembly

    # A copy of part of a buffer, or between differently shaped buffers, is a
    # word-range Blit through the same transfer material.
    range_copy_artifact = output / 'unity-buffer-range-copy'
    export_unity_artifact(
        range_copy_artifact,
        '--host-mlir', fixtures / 'unity_buffer_range_copy.mlir',
    )
    range_copy_manifest = json.loads(
        (range_copy_artifact / 'manifest.json').read_text())
    assert range_copy_manifest['program']['buffer_copy_program_slot'] is True
    range_copy_assembly = (range_copy_artifact / 'host.uasm').read_text()
    for expected in [
        '.export CopyWord',
        '"_VRC_TransferMode"',
        '"_VRC_TransferFirst"',
        '"_VRC_TransferCount"',
        '"_VRC_TransferDelta"',
    ]:
        assert expected in range_copy_assembly, (expected, range_copy_assembly)

    static_artifact = output / 'unity-static-tensor'
    export_unity_artifact(
        static_artifact,
        '--host-mlir', fixtures / 'static_tensor_table.mlir',
    )
    static_manifest = json.loads((static_artifact / 'manifest.json').read_text())
    assert static_manifest['program']['static_tensor_table_slot'] == (
        '__udoncl_static_tensors')
    assert static_manifest['static_tensors'][0]['name'] == 'weight'
    assert (static_artifact / 'static-tensors/tensor_0.bytes').read_bytes() == (
        b'\x00\x00\x80\x3f')
    static_assembly = (static_artifact / 'host.uasm').read_text()
    assert '.export __udoncl_static_tensors' in static_assembly
    print("Unity Host artifact API passed for full copies, range copies, and static tables")
