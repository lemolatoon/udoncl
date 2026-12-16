"""Build and re-export a finalized checkpoint retained by the installed SDK."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'runtime' / 'onnx'))
from onnx_builder import (  # noqa: E402
    attribute_int,
    graph_proto,
    model_proto,
    node_proto,
    tensor_proto,
    value_info_proto,
)


def run(*argv, error=None):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=180)
    if error is None:
        assert result.returncode == 0, (argv, result.stdout, result.stderr)
    else:
        assert result.returncode != 0 and error in result.stderr, (
            argv, result.stdout, result.stderr)
    return result


def snapshot(directory):
    return {path.relative_to(directory): path.read_bytes()
            for path in directory.rglob('*') if path.is_file()}


def model(directory, name, values):
    graph = graph_proto(
        name, [node_proto('Concat', ['input', 'weight'], ['output'], 'output',
                          attributes=(attribute_int('axis', 0),))],
        [tensor_proto('weight', [2, 2], values)],
        [value_info_proto('input', [2, 2])], [value_info_proto('output', [4, 2])],
    )
    (directory / f'{name}.onnx').write_bytes(model_proto(graph, opset=23))


def check_checkpoint(args, directory):
    sdk = directory / 'sdk'
    source = directory / 'source'
    build = directory / 'build'
    source.mkdir()
    model(source, 'first', [1., 2., 3., 4.])
    model(source, 'second', [5., 6., 7., 8.])
    (source / 'host.c').write_bytes((ROOT / 'tests/infrastructure/fixtures/artifact_checkpoint_host.c').read_bytes())
    (source / 'CMakeLists.txt').write_text('''\
cmake_minimum_required(VERSION 3.30)
project(retained_checkpoint LANGUAGES NONE)
find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonONNXOperators 0.1 CONFIG REQUIRED)
find_package(UdonONNXRuntime 0.1 CONFIG REQUIRED)
udoncl_add_onnx_host_library(models MODEL first first.onnx MODEL second second.onnx)
udoncl_add_host_library(host host.c)
target_include_directories(host INTERFACE "${UdonONNXRuntime_INCLUDE_DIRS}")
set(host_libraries models host UdonONNXRuntime::UdonONNXRuntime)
set(device_libraries UdonONNXOperators::UdonONNXOperators)
if(REJECT_ACCOUNTING_WITHOUT_EXTERN)
  udoncl_add_unity_library(invalid ASYNC_DEVICE_WORK_ACCOUNTING
    HOST_LIBRARIES ${host_libraries} LIBRARIES ${device_libraries})
endif()
udoncl_add_unity_library(retained OMIT_INTERMEDIATE_IR
  ASYNC_BUDGET_MODE EXTERN ASYNC_DEVICE_WORK_ACCOUNTING
  HOST_LIBRARIES ${host_libraries} LIBRARIES ${device_libraries}
  FINALIZED_ARTIFACT_DIRECTORY "${CMAKE_BINARY_DIR}/saved/finalized")
udoncl_add_unity_library(default OMIT_INTERMEDIATE_IR
  HOST_LIBRARIES ${host_libraries} LIBRARIES ${device_libraries})
udoncl_add_unity_library(budget_a OMIT_INTERMEDIATE_IR DEVICE_WORK_BUDGET device_cost=67108864
  HOST_LIBRARIES ${host_libraries} LIBRARIES ${device_libraries})
udoncl_add_unity_library(budget_b OMIT_INTERMEDIATE_IR
  DEVICE_WORK_BUDGET host_cost=12000,device_cost=134217728
  HOST_LIBRARIES ${host_libraries} LIBRARIES ${device_libraries})
get_target_property(saved retained UDONCL_FINALIZED_ARTIFACT_DIRECTORY)
if(NOT saved STREQUAL "${CMAKE_BINARY_DIR}/saved/finalized")
  message(FATAL_ERROR "Finalized directory property is missing")
endif()
get_property(default_retained TARGET default PROPERTY UDONCL_FINALIZED_ARTIFACT_DIRECTORY SET)
if(default_retained)
  message(FATAL_ERROR "Finalized checkpoints should be retained only when requested")
endif()
''', encoding='utf-8')
    run(args.cmake, '--install', args.project_build, '--prefix', sdk,
        '--component', 'UdonCLCompiler')
    configure = (args.cmake, '-S', source, '-G', args.generator,
                 f'-DCMAKE_MAKE_PROGRAM={args.make_program}', f'-DCMAKE_PREFIX_PATH={sdk}',
                 f'-DUDONCL_CLANG_EXECUTABLE={args.clang}',
                 f'-DUDONCL_LLVM_LINK_EXECUTABLE={args.llvm_link}')
    run(*configure, '-B', directory / 'invalid-build', '-DREJECT_ACCOUNTING_WITHOUT_EXTERN=ON',
        error='ASYNC_DEVICE_WORK_ACCOUNTING requires ASYNC_BUDGET_MODE EXTERN')
    run(*configure, '-B', build)
    for name in ('first', 'second'):
        assert (build / f'udoncl-onnx/models/{name}/host.mlir').is_file()
        for variant in ('budget_a', 'budget_b'):
            assert (build / f'udoncl/{variant}/onnx/{name}/host.mlir').is_file()
    assert not (build / 'udoncl/default/onnx').exists()
    build_target = (args.cmake, '--build', build, '--target', 'retained')
    run(*build_target)

    artifact = build / 'udoncl/retained/artifact'
    checkpoint_directory = build / 'saved/finalized'
    checkpoint = checkpoint_directory / 'artifact.mlir'
    assert 'artifact.finalized' in checkpoint.read_text(encoding='utf-8')
    assert len(list((checkpoint_directory / 'static-tensors').glob('*.bytes'))) == 2
    assert not (artifact / 'artifact.mlir').exists()
    assert not list(checkpoint_directory.glob('host.*.mlir'))
    commands = json.loads((artifact / 'manifest.json').read_text(encoding='utf-8'))['program']['async_commands']
    assert commands['frame_budget_mode'] == 'extern'
    assert commands['issued_device_work_slot'] == '__udoncl_issued_device_work'
    assert commands['issued_device_work_copy_word_cost'] == 17
    run(args.cmake, '--build', build, '--target', 'default')
    default = build / 'udoncl/default'
    commands = json.loads((default / 'artifact/manifest.json').read_text(encoding='utf-8'))['program']['async_commands']
    assert 'issued_device_work_slot' not in commands
    assert not list(default.rglob('artifact.mlir'))

    stamp = build / 'udoncl/retained/artifact.stamp'
    before = stamp.stat().st_mtime_ns
    run(*build_target)
    assert stamp.stat().st_mtime_ns == before
    checkpoint.unlink()
    run(*build_target)
    assert checkpoint.is_file()

    compiler = sdk / 'bin' / ('udonclc.exe' if sys.platform == 'win32' else 'udonclc')
    external = directory / 'external'
    delivery = directory / 'delivery'
    run(compiler, '--export-unity-artifact', checkpoint,
        '--external-static-model=second', '--static-data-shard-bytes=8',
        f'--external-static-data-output={delivery}', '-o', external)
    projected = json.loads((external / 'manifest.json').read_text(encoding='utf-8'))
    assert projected['schema_version'] == 2
    assert [tensor['storage'] for tensor in projected['static_tensors']] == [
        'bundled', 'external']
    assert len(list((delivery / 'static-shards').glob('*.bytes'))) == 2

    saved_bundle = snapshot(artifact)
    saved_checkpoint = snapshot(checkpoint_directory)
    invalid = build / 'invalid-host.mlir'
    invalid.write_text('not MLIR\n', encoding='utf-8')
    helper = sdk / 'lib/cmake/UdonCL/UdonCLCompileUnityLibrary.cmake'
    stage = (args.cmake, f'-DUDONCL_COMPILER={compiler}',
             f'-DUDONCL_HOST_MLIR={invalid}', '-DUDONCL_RUNTIME_VALIDATION=OFF',
             f'-DUDONCL_OUTPUT_DIRECTORY={artifact}', f'-DUDONCL_BUILD_ROOT={build}')
    run(*stage, f'-DUDONCL_FINALIZED_ARTIFACT_DIRECTORY={artifact / "nested"}',
        '-P', helper, error='require separate directories')
    run(*stage, f'-DUDONCL_FINALIZED_ARTIFACT_DIRECTORY={directory / "outside-build"}',
        '-P', helper, error='outside the CMake build tree')
    run(*stage,
        f'-DUDONCL_FINALIZED_ARTIFACT_DIRECTORY={checkpoint_directory}',
        '-P', helper, error='udonclc --emit-linked-artifact failed')
    assert snapshot(artifact) == saved_bundle
    assert snapshot(checkpoint_directory) == saved_checkpoint

    # An unsupported launch still exports the original artifact and tells
    # CMake callers why the physical partition was rejected.
    fallback = build / 'partition-fallback'
    warning = run(
        args.cmake, f'-DUDONCL_COMPILER={compiler}',
        f'-DUDONCL_HOST_MLIR={ROOT / "tests/infrastructure/fixtures/device-partition-broadcast.mlir"}',
        '-DUDONCL_RUNTIME_VALIDATION=OFF',
        f'-DUDONCL_OUTPUT_DIRECTORY={fallback}', f'-DUDONCL_BUILD_ROOT={build}',
        '-DUDONCL_DEVICE_TEXEL_FORMAT=rgba32_float',
        '-DUDONCL_DEVICE_WORK_BUDGET=device_cost=560000', '-P', helper,
    ).stderr
    assert 'estimated 622592 units, budget 560000' in warning, warning
    assert 'original dispatch retained' in warning, warning
    result = json.loads((fallback / 'manifest.json').read_text(encoding='utf-8'))
    assert [kernel['id'] for kernel in result['device']['kernels']] == [4096]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cmake', required=True)
    parser.add_argument('--generator', required=True)
    parser.add_argument('--make-program', required=True)
    parser.add_argument('--clang', type=Path, required=True)
    parser.add_argument('--llvm-link', type=Path, required=True)
    args = parser.parse_args()
    args.project_build = args.project_build.resolve()
    args.clang = args.clang.resolve()
    args.llvm_link = args.llvm_link.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.resolve()) as temporary:
        check_checkpoint(args, Path(temporary))


if __name__ == '__main__':
    main()
