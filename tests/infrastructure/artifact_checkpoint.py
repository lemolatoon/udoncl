"""Resume self-contained Unity compiler checkpoints and project weight policies."""

import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


compiler, clang, llvm_link, onnx_frontend, test_root = map(Path, sys.argv[1:])
compiler = compiler.resolve()
clang = clang.resolve()
llvm_link = llvm_link.resolve()
onnx_frontend = onnx_frontend.resolve()
root = Path(__file__).resolve().parents[2]
test_root.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root / 'runtime' / 'onnx'))
from onnx_builder import (  # noqa: E402
    attribute_int,
    graph_proto,
    model_proto,
    node_proto,
    tensor_proto,
    value_info_proto,
)


def run(*command, expected=0):
    result = subprocess.run(command, text=True, capture_output=True, timeout=180)
    assert result.returncode == expected, (command, result.stdout, result.stderr)
    return result


def compile_c_bitcode(source, output, *flags):
    run(clang, '-target', 'spir-unknown-unknown', '-x', 'c', '-std=c11',
        '-nostdlibinc', '-Xclang', '-fdefault-calling-conv=cdecl', '-O1',
        '-fno-inline', '-fno-discard-value-names',
        '-fomit-frame-pointer', '-ffp-contract=off', '-I' + str(root / 'include'),
        *flags, '-emit-llvm', '-c', source, '-o', output)
    return output


def compile_c(output):
    host = output / 'host.c'
    host.write_text(
        '#include <udoncl/export.h>\n'
        'UDONCL_PROGRAM("artifact_checkpoint");\n'
        'UDONCL_EXPORT int plus_one(int value) { return value + 1; }\n',
        encoding='utf-8',
    )
    return compile_c_bitcode(host, output / 'host.bc')


def compile_model_host(output):
    opencl = '-I' + str(root / 'third_party/OpenCL-Headers')
    onnx = '-I' + str(root / 'libraries/udononnxruntime/include')
    host = compile_c_bitcode(root / 'tests/infrastructure/fixtures/artifact_checkpoint_host.c',
                             output / 'program.bc', opencl, onnx)
    sessions = compile_c_bitcode(
        root / 'libraries/udononnxruntime/src/udononnxruntime.c',
        output / 'sessions.bc', opencl, onnx,
    )
    linked = output / 'host.bc'
    run(llvm_link, host, sessions, '-o', linked)
    plan = output / 'plan.json'
    capacity = output / 'capacity.h'
    run(compiler, '--plan-host-buffer-capacity', linked,
        '--capacity-header', capacity, '-o', plan)
    sources = [
        compile_c_bitcode(root / 'lib/Runtime/OpenCL' / f'{name}.c',
                          output / f'{name}.bc', opencl,
                          '-DUDONCL_AOT_ENABLE_BLAS=0', '-include', capacity)
        for name in ['OpenCLAOT', 'DeviceMemory']
    ]
    runtime = output / 'runtime.bc'
    run(llvm_link, *sources, '-o', runtime)
    device = output / 'device.bc'
    run(clang, '-target', 'spir-unknown-unknown', '-x', 'cl', '-cl-std=CL1.2',
        '-cl-kernel-arg-info', '-O0', '-Xclang', '-disable-O0-optnone',
        '-fomit-frame-pointer', '-ffp-contract=off', '-emit-llvm', '-c',
        root / 'libraries/udononnxoperators/device/reindex.cl', '-o', device)
    return ['--host-llvm', linked, '--host-library-llvm', runtime,
            '--host-buffer-plan', plan, '--device-llvm', device]


def model_inputs(directory, name, values):
    model = directory / f'{name}.onnx'
    host = directory / f'{name}.mlirbc'
    sidecars = directory / f'{name}-tensors'
    graph = graph_proto(
        name, [node_proto('Concat', ['input', 'weight'], ['output'], 'output',
                          attributes=(attribute_int('axis', 0),))],
        [tensor_proto('weight', [2, 2], values)],
        [value_info_proto('input', [2, 2])],
        [value_info_proto('output', [4, 2])],
    )
    model.write_bytes(model_proto(graph, opset=23))
    run(sys.executable, root / 'scripts/compile_onnx_mlir.py', model,
        '--frontend', onnx_frontend, '--lower-to-host', '--model-name', name,
        '--static-data-directory', sidecars, '-o', host)
    return ['--host-mlir', host, '--static-tensor-directory', sidecars]


def manifest(bundle):
    return json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))


def test_host_only(output):
    with tempfile.TemporaryDirectory(dir=output) as sources:
        host = compile_c(Path(sources))
        removed_mode = output / 'removed-mode'
        result = run(compiler, '--emit-unity-library-bundle', '--host-llvm', host,
                     '-o', removed_mode, expected=1)
        assert 'Unknown command line argument' in result.stderr
        assert not removed_mode.exists()
        device_work = output / 'host-only-device-work'
        result = run(compiler, '--emit-linked-artifact', '--async-device-work-accounting',
                     '--host-llvm', host, '-o', device_work, expected=1)
        assert '--async-device-work-accounting requires --async-budget-mode=extern' in result.stderr
        result = run(compiler, '--emit-linked-artifact', '--async-device-work-accounting',
                     '--async-budget-mode=extern', '--host-llvm', host,
                     '-o', device_work, expected=1)
        assert 'Device work accounting requires async commands' in result.stderr
        assert not device_work.exists()
        linked = output / 'linked'
        run(compiler, '--emit-linked-artifact', '--host-llvm', host, '-o', linked)
        stripped = output / 'linked-without-diagnostics'
        run(compiler, '--emit-linked-artifact', '--host-llvm', host,
            '--omit-intermediate-ir', '-o', stripped)
    linked = linked.rename(output / 'relocated')
    text = (linked / 'artifact.mlir').read_text(encoding='utf-8')
    assert 'artifact.linked' in text and 'artifact.export' in text
    assert 'udonasm.stage' not in text
    damaged, removed = re.subn(r'public_name = "PlusOne", ', '', text, count=1)
    assert removed == 1
    malformed = linked / 'malformed.mlir'
    malformed.write_text(damaged, encoding='utf-8')
    result = run(compiler, '--finalize-artifact', malformed,
                 '-o', output / 'malformed', expected=1)
    assert 'invalid compiler export record identity' in result.stderr
    finalized = output / 'finalized'
    run(compiler, '--finalize-artifact', linked / 'artifact.mlir', '-o', finalized)
    text = (finalized / 'artifact.mlir').read_text(encoding='utf-8')
    assert 'artifact.finalized' in text and 'udonasm.stage' in text
    assert run(compiler, '--finalize-artifact', finalized / 'artifact.mlir',
               '-o', output / 'bad-stage', expected=1).stderr
    assert 'expected one finalized artifact' in run(
        compiler, '--export-unity-artifact', linked / 'artifact.mlir',
        '-o', output / 'unfinalized', expected=1).stderr
    sync_extern = output / 'sync-extern'
    invalid_mode = run(
        compiler, '--configure-artifact', finalized / 'artifact.mlir',
        '--async-budget-mode=extern', '-o', sync_extern, expected=1)
    assert 'extern async frame budget requires async commands' in invalid_mode.stderr, invalid_mode.stderr
    assert not sync_extern.exists()
    staged = output / 'resumed'
    run(compiler, '--export-unity-artifact', finalized / 'artifact.mlir',
        '-o', staged)
    exported = manifest(staged)
    assert 'static_tensors' not in exported
    entry, = exported['exports']
    assert entry['public_name'] == 'PlusOne'
    assert f'.export {entry["udon_event"]}' in (
        staged / 'host.uasm').read_text(encoding='utf-8')
    assert 'diagnostic_ir' in text
    for name in ('frontend.recovered.mlir', 'host.async-runtime.mlir',
                 'host.udon-async.mlir'):
        assert (linked / name).read_bytes() == (finalized / name).read_bytes()
        assert (finalized / name).read_bytes() == (staged / name).read_bytes()
    program = exported['program']
    assert program['async_ir'] == 'host.async-runtime.mlir'
    assert program['udon_async_ir'] == 'host.udon-async.mlir'
    assert program['ir'] == 'host.udonasm.mlir'

    lean_finalized = output / 'finalized-without-diagnostics'
    lean_staged = output / 'resumed-without-diagnostics'
    run(compiler, '--finalize-artifact', stripped / 'artifact.mlir', '-o', lean_finalized)
    run(compiler, '--export-unity-artifact', lean_finalized / 'artifact.mlir', '-o', lean_staged)
    assert not list(lean_staged.glob('*.mlir'))
    assert not {'async_ir', 'udon_async_ir', 'ir'} & manifest(lean_staged)['program'].keys()
    for name in ('host.uasm', 'binding.cs', 'display.shader'):
        assert (lean_staged / name).read_bytes() == (staged / name).read_bytes(), name
    for key in ('exports', 'public_abi_fingerprint'):
        assert manifest(lean_staged)[key] == manifest(staged)[key], key


def check_async_budget_modes(output, linked, finalized, embedded, linked_extern):
    def sidecars(checkpoint):
        return {file.relative_to(checkpoint): file.read_bytes()
                for file in checkpoint.rglob('*') if file.is_file()
                and file.name != 'artifact.mlir'}

    base_manifest = manifest(embedded)
    assert 'frame_budget_mode' not in base_manifest['program']['async_commands']
    local_binding = (embedded / 'binding.cs').read_bytes()
    assert b'TrySetAsyncFrameBudget(' in local_binding
    assert b'UdonclAsyncBudgetProvider' not in local_binding

    for stage, original in (('linked', linked), ('finalized', finalized)):
        configured = output / f'{stage}-extern'
        run(compiler, '--configure-artifact', original / 'artifact.mlir',
            '--async-budget-mode=extern', '-o', configured)
        text = (configured / 'artifact.mlir').read_text(encoding='utf-8')
        assert f'"artifact.{stage}"' in text
        assert '#artifact<async_budget_mode extern>' in text
        assert sidecars(configured) == sidecars(original)

    malformed = output / 'finalized-extern/invalid-mode.mlir'
    malformed.write_text(text.replace('#artifact<async_budget_mode extern>',
                                      '#artifact<async_budget_mode invalid>'), encoding='utf-8')
    bad_mode = run(compiler, '--export-unity-artifact', malformed,
                   '-o', output / 'invalid-mode', expected=1)
    assert 'to be one of: local, extern' in bad_mode.stderr, bad_mode.stderr

    def check_extern_export(name, checkpoint):
        exported = output / name
        run(compiler, '--export-unity-artifact', checkpoint / 'artifact.mlir',
            '-o', exported)
        projected = manifest(exported)
        assert projected['program']['async_commands'] == {
            **base_manifest['program']['async_commands'],
            'frame_budget_mode': 'extern',
        }
        for field in ('exports', 'public_abi_fingerprint', 'static_tensors', 'device'):
            assert projected[field] == base_manifest[field], field
        assert (exported / 'host.uasm').read_bytes() == (embedded / 'host.uasm').read_bytes()
        binding = (exported / 'binding.cs').read_text(encoding='utf-8')
        assert 'global::Udoncl.Runtime.UdonclAsyncBudgetProvider' in binding
        assert 'serializedObject.FindProperty("asyncBudgetProvider")' in binding
        assert 'TrySetAsyncFrameBudget(' not in binding

    check_extern_export('bundle-extern', output / 'finalized-extern')
    for name, original in (('linked-extern', output / 'linked-extern'),
                           ('frontend-extern', linked_extern)):
        staged = output / f'finalized-from-{name}'
        run(compiler, '--finalize-artifact', original / 'artifact.mlir', '-o', staged)
        check_extern_export(f'bundle-from-{name}', staged)

    restored = output / 'restored-local'
    run(compiler, '--configure-artifact', output / 'finalized-extern/artifact.mlir',
        '--async-budget-mode=local', '-o', restored)
    restored_bundle = output / 'bundle-local'
    run(compiler, '--export-unity-artifact', restored / 'artifact.mlir', '-o', restored_bundle)
    assert manifest(restored_bundle) == base_manifest
    assert (restored_bundle / 'binding.cs').read_bytes() == local_binding
    assert '--async-budget-mode is required with --configure-artifact' in run(
        compiler, '--configure-artifact', finalized / 'artifact.mlir',
        '-o', output / 'missing-mode', expected=1).stderr
    assert '--async-budget-mode requires --emit-linked-artifact or --configure-artifact' in run(
        compiler, '--export-unity-artifact', finalized / 'artifact.mlir',
        '--async-budget-mode=extern', '-o', output / 'export-override', expected=1).stderr


def check_issued_device_work(output, tracked, finalized, embedded):
    slot = '__udoncl_issued_device_work'
    prepared = output / 'finalized-device-work'
    run(compiler, '--finalize-artifact', tracked / 'artifact.mlir', '-o', prepared)
    for checkpoint in (tracked, prepared):
        assert f'issued_device_work_slot = "{slot}"' in (
            checkpoint / 'artifact.mlir').read_text(encoding='utf-8')

    bundle = output / 'bundle-device-work'
    run(compiler, '--export-unity-artifact', prepared / 'artifact.mlir', '-o', bundle)
    original = manifest(embedded)
    assert manifest(bundle)['program']['async_commands'] == {
        **original['program']['async_commands'],
        'frame_budget_mode': 'extern',
        'issued_device_work_slot': slot,
        'issued_device_work_copy_word_cost': 24,
    }
    for field in ('exports', 'public_abi_fingerprint', 'static_tensors', 'device'):
        assert manifest(bundle)[field] == original[field], field
    assembly = (bundle / 'host.uasm').read_text(encoding='utf-8')
    assert f'{slot}: %SystemInt64' in assembly
    assert f'{slot}_active: %SystemBoolean' in assembly
    assert slot not in (embedded / 'host.uasm').read_text(encoding='utf-8')
    assert 'ChargeDeviceWork(' in (bundle / 'binding.cs').read_text(encoding='utf-8')

    local = output / 'local-device-work'
    local_bundle = output / 'bundle-local-device-work'
    run(compiler, '--configure-artifact', prepared / 'artifact.mlir',
        '--async-budget-mode=local', '-o', local)
    run(compiler, '--export-unity-artifact', local / 'artifact.mlir', '-o', local_bundle)
    assert manifest(local_bundle)['program']['async_commands'] == original['program']['async_commands']
    assert (local_bundle / 'host.uasm').read_text(encoding='utf-8') == assembly
    assert 'ChargeDeviceWork(' not in (local_bundle / 'binding.cs').read_text(encoding='utf-8')

    late = output / 'late-device-work'
    result = run(compiler, '--configure-artifact', finalized / 'artifact.mlir',
                 '--async-budget-mode=extern', '--async-device-work-accounting',
                 '-o', late, expected=1)
    assert '--async-device-work-accounting requires --emit-linked-artifact' in result.stderr
    assert not late.exists()
    original_text = (finalized / 'artifact.mlir').read_text(encoding='utf-8')
    assert 'issued_device_work_slot' not in original_text
    malformed = finalized / 'missing-work-slot.mlir'
    forged, replacements = re.subn(r'async_commands = \{',
                                   f'async_commands = {{issued_device_work_slot = "{slot}", '
                                   'issued_device_work_copy_word_cost = 17 : i64, ',
                                   original_text, count=1)
    assert replacements == 1
    malformed.write_text(forged, encoding='utf-8')
    result = run(compiler, '--export-unity-artifact', malformed,
                 '-o', late, expected=1)
    assert 'Device work counter' in result.stderr, result.stderr
    assert not late.exists()


def retain_unity_fixture(source, name):
    destination = test_root.resolve() / name
    assert not destination.is_symlink() and not destination.is_junction()
    with tempfile.TemporaryDirectory(dir=destination.parent) as backup:
        previous = Path(backup) / name
        if destination.exists():
            recorded = manifest(destination)['program']
            assert recorded['name'] == 'artifact_checkpoint_models'
            assert recorded['async_commands']['frame_budget_mode'] == 'extern'
            destination.replace(previous)
        try:
            source.replace(destination)
        except OSError:
            if previous.exists():
                previous.replace(destination)
            raise


def test_two_models(output):
    values = [[1., 2., 3., 4.], [5., 6., 7., 8.]]
    with tempfile.TemporaryDirectory(dir=output) as sources:
        sources = Path(sources)
        host = compile_model_host(sources)
        first = model_inputs(sources, 'first', values[0])
        second = model_inputs(sources, 'second', values[1])
        linked = output / 'models-linked'
        run(compiler, '--emit-linked-artifact', *host,
            *first, *second, '-o', linked)
        linked_extern = output / 'models-linked-extern'
        run(compiler, '--emit-linked-artifact', '--async-budget-mode=extern',
            *host, *first, *second, '-o', linked_extern)
        linked_device_work = output / 'models-linked-device-work'
        run(compiler, '--emit-linked-artifact', '--async-budget-mode=extern',
            '--async-device-work-accounting', '--device-work-budget=fragment_weight=23',
            *host, *first, *second,
            '-o', linked_device_work)
    linked = linked.rename(output / 'models-relocated')
    text = (linked / 'artifact.mlir').read_text(encoding='utf-8')
    assert len(re.findall(r'artifact\.model\b', text)) == 2, text[:2000]
    assert len(re.findall(r'artifact\.static_tensor\b', text)) == 2, text[:2000]
    assert 'source_id' in text and 'tensor_0.bytes' in text
    assert 'vrcgpu.kernel' in text and 'udonasm.stage' not in text
    assert all(path.stat().st_size == 16 for path in linked.rglob('*.bytes'))

    finalized = output / 'models-finalized'
    run(compiler, '--finalize-artifact', linked / 'artifact.mlir', '-o', finalized)
    finalized = finalized.rename(output / 'relocated-finalized')
    embedded = output / 'embedded'
    external = output / 'external'
    delivery = output / 'delivery'
    for bundle, policy in (
        (embedded, []),
        (external, ['--external-static-model=second',
                    '--static-data-shard-bytes=8',
                    f'--external-static-data-output={delivery}']),
    ):
        run(compiler, '--export-unity-artifact', finalized / 'artifact.mlir',
            *policy, '-o', bundle)
    bundled = manifest(embedded)
    outsourced = manifest(external)
    assert outsourced['schema_version'] == 2
    assert bundled['program']['async_commands']['completion_event'] == (
        '__udoncl_async_complete')
    assert bundled['program']['typed_heap_initializers']
    assert bundled['public_abi_fingerprint'] == outsourced['public_abi_fingerprint']
    assert (embedded / 'host.uasm').read_bytes() == (external / 'host.uasm').read_bytes()
    check_async_budget_modes(output, linked, finalized, embedded, linked_extern)
    check_issued_device_work(output, linked_device_work, finalized, embedded)
    install = 'public int TryInstallStaticTensors(Texture2D[] textures)'
    assert install not in (embedded / 'binding.cs').read_text(encoding='utf-8')
    binding = (external / 'binding.cs').read_text(encoding='utf-8')
    assert install in binding and 'if (program == null || !staticTensorsInstalled)' in binding
    # UdonSharp 3.10.5 cannot lower the C# `as` operator for a Texture2D array.
    assert ' as Texture2D[]' not in binding
    assert 'return (Texture2D[])' in binding
    resources = {record['name']: record for record in bundled['resources']}
    for tensor, expected_values in zip(bundled['static_tensors'], values, strict=True):
        path = resources[tensor['resource']]['path']
        assert (embedded / path).read_bytes() == struct.pack('<4f', *expected_values)

    first, second = outsourced['static_tensors']
    assert first['storage'] == 'bundled' and 'resource' in first
    assert second['storage'] == 'external' and 'resource' not in second
    assert len(list((external / 'static-tensors').glob('*.bytes'))) == 1
    assert not (external / 'static-shards').exists()
    catalog = json.loads((external / outsourced['static_data_catalog']).read_text())
    shards = catalog['shards']
    assert len(shards) == 2
    packed = bytearray(16)
    covered = []
    for shard in shards:
        data = (delivery / shard['file']).read_bytes()
        assert len(data) == shard['bytes'] <= 8
        for segment in shard['segments']:
            assert segment['tensor_id'] == second['id']
            start = segment['tensor_offset']
            end = start + segment['bytes']
            shard_start = segment['shard_offset']
            packed[start:end] = data[shard_start:shard_start + segment['bytes']]
            covered.extend(range(start, end))
    assert sorted(covered) == list(range(16))
    assert packed == struct.pack('<4f', *values[1])

    def reject_export(name, *options):
        destination = output / name
        result = run(compiler, '--export-unity-artifact', finalized / 'artifact.mlir',
                     *options, '-o', destination, expected=1)
        assert not destination.exists()
        return result.stderr

    assert "no immutable static tensors for model 'missing'" in reject_export(
        'unknown-model', '--external-static-model=missing')
    assert 'invalid immutable static tensor ID -1' in reject_export(
        'invalid-tensor', '--external-static-tensors=-1')
    assert 'outside the input artifact' in reject_export(
        'nested-data', '--external-static-model=second', '--static-data-shard-bytes=8',
        f'--external-static-data-output={finalized / "data"}')
    checkpoint = finalized / 'artifact.mlir'
    before = checkpoint.read_text(encoding='utf-8')
    changed, count = re.subn(
        r'("artifact\.static_tensor"[^\n]+width = )4(?= : i64[^\n]+model = "second")',
        r'\g<1>8', before,
    )
    assert count == 1
    checkpoint.write_text(changed, encoding='utf-8')
    wrong_data = output / 'bad-geometry-delivery'
    assert 'inconsistent checkpoint texture geometry' in reject_export(
        'bad-geometry', '--external-static-model=second',
        '--static-data-shard-bytes=8', f'--external-static-data-output={wrong_data}')
    assert not wrong_data.exists()
    checkpoint.write_text(before, encoding='utf-8')
    assert (delivery / outsourced['static_data_catalog']).read_bytes() == (
        external / outsourced['static_data_catalog']).read_bytes()
    sidecar = finalized / 'static-tensors/tensor_0.bytes'
    original = sidecar.read_bytes()
    try:
        sidecar.write_bytes(bytes(16))
        assert 'invalid immutable static tensor payload for ID 0' in reject_export(
            'corrupt-sidecar')
    finally:
        sidecar.write_bytes(original)


def test_device(output):
    fixture = root / 'tests/infrastructure/fixtures'
    kernels = (fixture / 'synthesized_rotary.mlir').read_text(encoding='utf-8')
    host = (fixture / 'unity_synthesized_dispatch.mlir').read_text(encoding='utf-8')
    host = re.sub(r'^.*udondnn_large_op_tensor.*$', '', host, flags=re.MULTILINE)
    with tempfile.TemporaryDirectory(dir=output) as sources:
        host_path = Path(sources) / 'host.mlir'
        host_path.write_text('module attributes {udoncl.program = "checkpoint_device"} {\n'
                             + kernels + host + '}\n', encoding='utf-8')
        linked = output / 'device-linked'
        run(compiler, '--emit-linked-artifact', '--host-mlir', host_path,
            '--capture-dispatch-sites=0', '-o', linked)
    text = (linked / 'artifact.mlir').read_text(encoding='utf-8')
    assert 'module @device' in text and 'vrcgpu.kernel' in text
    assert 'gpu.module' not in text and 'artifact.capture' in text
    finalized = output / 'device-finalized'
    run(compiler, '--finalize-artifact', linked / 'artifact.mlir', '-o', finalized)
    resumed = output / 'device-resumed'
    run(compiler, '--export-unity-artifact', finalized / 'artifact.mlir', '-o', resumed)
    library = manifest(resumed)
    assert library['device']['kernels'][0]['id'] == 4096
    assert library['dispatch_sites'][0]['kernel_id'] == 4096
    assert library['dispatch_materials'][0]['kernel_id'] == 4096
    for name in ('host.uasm', 'kernels/kernel_4096.shader', 'kernels/kernel_4096.hlsl'):
        assert (resumed / name).stat().st_size > 0, name


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=test_root.resolve()) as temporary:
        output = Path(temporary)
        test_host_only(output)
        test_two_models(output)
        test_device(output)
        retain_unity_fixture(output / 'bundle-extern', 'unity-extern')
        retain_unity_fixture(output / 'bundle-device-work', 'unity-extern-device-work')
