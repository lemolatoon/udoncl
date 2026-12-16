"""Build Unity libraries whose Host links an MLIR Host link library through
the CMake package (UDONCL_HOST_LINK_LIBRARIES)."""

import argparse
from pathlib import Path
import shutil
import subprocess

SQRT_EXTERN = 'EXTERN, "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"'
FLOOR_EXTERN = ('EXTERN, '
                '"UnityEngineMathf.__Floor__SystemSingle__SystemSingle"')


def run(command):
    subprocess.run([str(item) for item in command], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--project-build', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cmake', required=True)
    parser.add_argument('--generator', required=True)
    parser.add_argument('--make-program', required=True)
    parser.add_argument('--clang', required=True)
    parser.add_argument('--llvm-link', required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    install = output / 'install'
    consumer = output / 'consumer'
    run([args.cmake, '--install', args.project_build.resolve(), '--prefix',
         install, '--component', 'UdonCLCompiler'])
    # The project is copied so that the test can change its link library.
    source = output / 'source'
    shutil.copytree(root / 'tests/infrastructure/host_link_libraries', source)
    configure = [
        args.cmake, '-S', source, '-G', args.generator,
        f'-DCMAKE_MAKE_PROGRAM={args.make_program}',
        f'-DUdonCL_DIR={install / "lib/cmake/UdonCL"}',
        f'-DUDONCL_CLANG_EXECUTABLE={Path(args.clang).resolve()}',
        f'-DUDONCL_LLVM_LINK_EXECUTABLE={Path(args.llvm_link).resolve()}',
    ]
    run([*configure, '-B', consumer])
    run([args.cmake, '--build', consumer, '--target', 'libm_unity',
         'libm_rt'])

    # The stubs the Host calls are linked from both link libraries into both
    # Unity libraries, also when the OpenCL runtime is linked after Host
    # analysis; the unused stub is not.
    for target in ['libm_unity', 'libm_rt']:
        uasm = (consumer / 'udoncl' / target / 'artifact/host.uasm').read_text(
            encoding='utf-8')
        assert SQRT_EXTERN in uasm, (target, uasm)
        assert FLOOR_EXTERN in uasm, (target, uasm)
        assert 'UnityEngineMathf.__Abs__' not in uasm, (target, uasm)

    # The link library is a build dependency: a change rebuilds the Unity
    # library.
    stamp = consumer / 'udoncl/libm_unity/artifact.stamp'
    before = stamp.stat().st_mtime_ns
    library = source / 'libm.mlir'
    library.write_text(library.read_text(encoding='utf-8') + '\n',
                       encoding='utf-8')
    run([args.cmake, '--build', consumer, '--target', 'libm_unity'])
    assert stamp.stat().st_mtime_ns != before

    # A link library is named by an absolute path.
    relative = subprocess.run(
        [*map(str, configure), '-B', str(output / 'relative'),
         '-DUDONCL_TEST_RELATIVE_LINK_LIBRARY=ON'],
        text=True, capture_output=True)
    assert relative.returncode != 0, relative.stdout
    assert 'UDONCL_HOST_LINK_LIBRARIES' in relative.stderr, relative.stderr
    print('host_link_libraries=passed')


if __name__ == '__main__':
    main()
