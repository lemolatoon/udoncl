"""Compile the UdonHostUtils C sources natively and run behavior tests.

No Udon VM or Host IR interpreter runs general Host C, so the behavior of the
library code is checked natively: the same sources and headers as the Host
link library (UdonHostUtilsSources.cmake), compiled for the host machine by
the pinned Clang without system headers. The UdonCL headers give
udon_int32_array_t and udon_string_t their native definitions, so the
bridges to Udon arrays and strings run on C structures. The tests and their
driver use the native C library; the library defines only udon* names.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

# The behavior tests, tests/infrastructure/runtime/udonhostutils_<module>.c, which
# tests/infrastructure/runtime/udonhostutils_main.c runs.
MODULES = ['utf', 'array', 'sort']


def run(command):
    subprocess.run([str(item) for item in command], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clang', required=True)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source', action='append', default=[],
                        help='source relative to libraries/udonhostutils')
    parser.add_argument('--include', action='append', default=[],
                        help='public include directory relative to the root')
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    runtime = ['-fms-runtime-lib=dll'] if sys.platform == 'win32' else []
    extension = '.obj' if sys.platform == 'win32' else '.o'
    includes = [f'-I{root / include}'
                for include in [*args.include, 'include']]
    # The library is freestanding like the Host link library.
    library_flags = [
        *runtime, '-std=c11', '-O1', '-ffp-contract=off', '-nostdlibinc',
        '-ffreestanding', '-fno-builtin', '-Wall', '-Werror', *includes,
    ]
    objects = []
    for source in args.source:
        objects.append(output / f'{len(objects)}-{Path(source).stem}{extension}')
        run([args.clang, *library_flags, '-c',
             root / 'libraries/udonhostutils' / source, '-o', objects[-1]])
    test_flags = [*runtime, '-std=c11', '-O1', '-Wall', '-Werror', *includes]
    for module in MODULES:
        objects.append(output / f'udonhostutils_{module}{extension}')
        run([args.clang, *test_flags, '-c',
             root / f'tests/infrastructure/runtime/udonhostutils_{module}.c', '-o',
             objects[-1]])
    main_object = output / f'udonhostutils_main{extension}'
    run([args.clang, *test_flags, '-c',
         root / 'tests/infrastructure/runtime/udonhostutils_main.c', '-o', main_object])
    executable = output / 'udonhostutils-native'
    if sys.platform == 'win32':
        executable = executable.with_suffix('.exe')
    run([args.clang, *runtime, main_object, *objects, '-o', executable])
    result = subprocess.run([str(executable)], text=True, capture_output=True)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    assert result.returncode == 0, result.returncode
    for module in MODULES:
        assert f'udonhostutils_{module}=passed' in result.stdout, result.stdout
    print('udonhostutils_native=passed')


if __name__ == '__main__':
    main()
