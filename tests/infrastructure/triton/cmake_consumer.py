"""Build both source and TTIR Triton libraries through the public CMake package."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', type=Path, required=True)
    parser.add_argument('--opt', type=Path, required=True)
    parser.add_argument('--clang', type=Path, required=True)
    parser.add_argument('--llvm-link', type=Path, required=True)
    parser.add_argument('--python')
    parser.add_argument('--ttir-only', action='store_true')
    parser.add_argument('--wsl-distribution')
    parser.add_argument('--ninja', type=Path)
    parser.add_argument('--cmake-package-dir', type=Path)
    args = parser.parse_args()
    if not args.ttir_only and not args.python:
        parser.error('--python is required to test SOURCE')
    fixtures = Path(__file__).resolve().parent
    package = args.cmake_package_dir or fixtures.parents[2] / 'cmake'
    variants = ('from_ttir',) if args.ttir_only else ('from_python', 'from_ttir')

    with tempfile.TemporaryDirectory(prefix='udoncl-triton-cmake-') as directory:
        project = Path(directory).resolve()
        build = project / 'build'
        for name in ('launch.c', 'vector_add.py', 'vector_add.ttir'):
            shutil.copyfile(fixtures / name, project / name)
        tiled = fixtures.parents[1] / 'lit/TritonToGather/dot-tiled-2d.mlir'
        shutil.copyfile(tiled, project / 'tiled_dot.ttir')
        tiled_launch = {
            'schema_version': 1,
            'kernel': 'tiled_dot_kernel',
            'num_warps': 4,
            'grid': ['2', '2', '1'],
            'arguments': [{'name': name, 'type': '*fp32'} for name in ('a', 'b', 'c', 'out')],
        }
        (project / 'tiled_dot.json').write_text(json.dumps(tiled_launch), encoding='utf-8')
        metadata = json.loads((fixtures / 'vector_add.json').read_text(encoding='utf-8'))
        dynamic_grid = metadata['grid']
        metadata['grid'] = ['2', '1', '1']
        (project / 'vector_add.json').write_text(json.dumps(metadata), encoding='utf-8')
        (project / 'CMakeLists.txt').write_text('''
cmake_minimum_required(VERSION 3.30)
project(triton_consumer LANGUAGES NONE)
find_package(UdonCL 0.1 REQUIRED CONFIG)
set(variants from_ttir)
if(NOT UDONCL_TEST_TTIR_ONLY)
  udoncl_add_triton_library(from_python
    SOURCE vector_add.py KERNEL_NAME add_kernel
    SIGNATURE "*fp32,*fp32,*fp32,i32,256" NUM_WARPS 4
    GRID "n_elements / 256 + (n_elements % 256 != 0),1,1"
    BUFFER_SIZES 259 259 259)
  list(APPEND variants from_python)
endif()
udoncl_add_triton_library(from_ttir CONFIGURE_DEVICE
  TTIR vector_add.ttir LAUNCH_METADATA vector_add.json
  BUFFER_SIZES 259 259 259)
get_target_property(device from_ttir UDONCL_TRITON_DEVICE_MLIR)
if(NOT EXISTS "${device}")
  message(FATAL_ERROR "CONFIGURE_DEVICE did not publish existing device MLIR")
endif()
udoncl_add_triton_library(from_tiled_ttir CONFIGURE_DEVICE
  TTIR tiled_dot.ttir LAUNCH_METADATA tiled_dot.json
  BUFFER_SIZES 215 311 297 273)
udoncl_add_host_library(launch_host launch.c)
foreach(variant IN LISTS variants)
  udoncl_add_unity_library(${variant}_artifact
    LIBRARIES ${variant}
    HOST_LIBRARIES launch_host UdonCL::OpenCLRuntime
    OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${variant}-artifact")
endforeach()
''', encoding='utf-8')
        configure = [
            'cmake', '-S', project, '-B', build, '-G', 'Ninja',
            f'-DUdonCL_DIR={package.resolve()}',
            f'-DUDONCLC_EXECUTABLE={args.compiler.resolve()}',
            f'-DUDONCL_OPT_EXECUTABLE={args.opt.resolve()}',
            f'-DUDONCL_CLANG_EXECUTABLE={args.clang.resolve()}',
            f'-DUDONCL_LLVM_LINK_EXECUTABLE={args.llvm_link.resolve()}',
        ]
        if args.ttir_only:
            configure.append('-DUDONCL_TEST_TTIR_ONLY=ON')
        else:
            configure.append(f'-DUDONCL_TRITON_PYTHON_EXECUTABLE={args.python}')
        if args.wsl_distribution:
            configure.append(f'-DUDONCL_TRITON_WSL_DISTRIBUTION={args.wsl_distribution}')
        if args.ninja:
            configure.append(f'-DCMAKE_MAKE_PROGRAM={args.ninja}')
        subprocess.run(configure, check=True)
        tiled_device = (build / 'udoncl-triton/from_tiled_ttir/device.mlir').read_text(encoding='utf-8')
        assert 'gpu.func @tiled_dot_kernel' in tiled_device
        assert 'vrc.triton_program_grid = array<i32: 2, 2, 1>' in tiled_device

        command = ['cmake', '--build', build, '--target', *(f'{variant}_artifact' for variant in variants)]
        subprocess.run(command, check=True)
        python_dir = build / 'udoncl-triton/from_python'
        ttir_dir = build / 'udoncl-triton/from_ttir'
        if not args.ttir_only:
            assert (python_dir / 'kernel.ttir').read_text() == (project / 'vector_add.ttir').read_text()
            launch = json.loads((python_dir / 'launch.json').read_text())
            assert launch == dict(metadata, grid=dynamic_grid)
        for variant in variants:
            artifacts = build / 'udoncl-triton' / variant
            assert 'gpu.func @add_kernel' in (artifacts / 'device.mlir').read_text()
            assert 'llvm.func @add_kernel_launch' in (artifacts / 'launcher.mlir').read_text()
            manifest = build / f'{artifacts.name}-artifact' / 'manifest.json'
            assert manifest.is_file()
            assert 'add_kernel' in manifest.read_text(encoding='utf-8')

        # The supplied TTIR bypasses the Python stage and still depends on its launch spec.
        tracked = [ttir_dir / 'launcher.mlir']
        if not args.ttir_only:
            tracked.append(python_dir / 'kernel.ttir')
        tracked.extend(build / f'{variant}-artifact' / 'manifest.json' for variant in variants)
        stamps = [path.stat().st_mtime_ns for path in tracked]
        subprocess.run(command, check=True)
        assert [path.stat().st_mtime_ns for path in tracked] == stamps
        if not args.ttir_only:
            with (project / 'vector_add.py').open('a', encoding='utf-8') as kernel:
                kernel.write('\n# Verify source dependency tracking.\n')
        (project / 'vector_add.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        subprocess.run(command, check=True)
        assert all(path.stat().st_mtime_ns > stamp for path, stamp in zip(tracked, stamps))
        metadata['grid'] = ['1', '1', '1']
        (project / 'vector_add.json').write_text(json.dumps(metadata), encoding='utf-8')
        mismatch = subprocess.run(command, capture_output=True, text=True)
        assert mismatch.returncode != 0
        assert 'grid' in (mismatch.stdout + mismatch.stderr).lower()


if __name__ == '__main__':
    main()
