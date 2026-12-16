"""Compile the UdonLibC C sources natively and run behavior tests.

No Udon VM or Host IR interpreter runs general Host C, so the behavior of the
library code is checked natively: the same Picolibc and UdonLibC sources,
headers and configuration (picolibc.h, the UdonLibC compile definitions) as
the Host link library, compiled for the host machine by the pinned Clang
without system headers. tests/infrastructure/runtime/udonlibc_rename.h renames every library
symbol to udonlibc_<name>, so the native C library that the test driver uses
is not replaced.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

# The behavior tests, tests/infrastructure/runtime/udonlibc_<module>.c, which
# tests/infrastructure/runtime/udonlibc_main.c runs.
MODULES = ['string', 'ctype', 'stdlib', 'math', 'stdio', 'malloc', 'printf',
           'printf_int', 'print', 'sort']
# The arena of malloc in the native tests (UDONLIBC_HEAP_BYTES).
HEAP_BYTES = 4096


def run(command):
    subprocess.run([str(item) for item in command], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clang', required=True)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source', action='append', default=[],
                        help='Picolibc source relative to third_party/picolibc')
    parser.add_argument('--udonlibc-source', action='append', default=[],
                        help='UdonLibC source relative to libraries/udonlibc')
    parser.add_argument('--picolibc-wrapper-source', action='append',
                        default=[],
                        help='UdonLibC source that includes Picolibc sources, '
                             'relative to libraries/udonlibc')
    parser.add_argument('--include', action='append', default=[],
                        help='public include directory relative to the root')
    parser.add_argument('--private-include', action='append', default=[],
                        help='Picolibc include directory relative to '
                             'third_party/picolibc')
    parser.add_argument('--definition', action='append', default=[])
    parser.add_argument('--heap-source', action='append', default=[],
                        help='Host source of the malloc arena relative to '
                             'libraries/udonlibc')
    parser.add_argument('--stdio-buffer-source', action='append', default=[],
                        help='stdio buffer backend source relative to '
                             'libraries/udonlibc')
    parser.add_argument('--stdio-debuglog-source', action='append',
                        default=[],
                        help='stdio Debug.Log backend source relative to '
                             'libraries/udonlibc')
    args = parser.parse_args()
    root = args.root.resolve()
    picolibc = root / 'third_party/picolibc'
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    runtime = ['-fms-runtime-lib=dll'] if sys.platform == 'win32' else []
    extension = '.obj' if sys.platform == 'win32' else '.o'
    library_flags = [
        *runtime, '-std=c11', '-O1', '-ffp-contract=off', '-nostdlibinc',
        '-ffreestanding', '-fno-builtin', '-Werror=implicit-function-declaration',
        *(f'-D{definition}' for definition in args.definition),
        '-include', root / 'tests/infrastructure/runtime/udonlibc_rename.h',
        *(f'-I{root / include}' for include in args.include),
        # <udoncl/export.h>, as in libraries/udonlibc/CMakeLists.txt.
        f'-I{root / "include"}',
    ]
    objects = []
    for index, source in enumerate(args.source):
        objects.append(output / f'{index}-{Path(source).stem}{extension}')
        # Picolibc's headers come before the UdonLibC replacements, as in
        # libraries/udonlibc/CMakeLists.txt.
        run([args.clang, f'-I{picolibc / "libc/include"}', *library_flags,
             *(f'-I{picolibc / include}' for include in args.private_include),
             '-c', picolibc / source, '-o', objects[-1]])
    for source in args.udonlibc_source:
        objects.append(output / f'{len(objects)}-{Path(source).stem}{extension}')
        run([args.clang, *library_flags, '-c',
             root / 'libraries/udonlibc' / source, '-o', objects[-1]])
    # The UdonLibC sources that include Picolibc sources are compiled like
    # them.
    for source in args.picolibc_wrapper_source:
        objects.append(output / f'{len(objects)}-{Path(source).stem}{extension}')
        run([args.clang, f'-I{picolibc / "libc/include"}', *library_flags,
             *(f'-I{picolibc / include}' for include in args.private_include),
             '-c', root / 'libraries/udonlibc' / source, '-o', objects[-1]])
    # The arena of malloc is Host C that every consumer compiles with its
    # own UDONLIBC_HEAP_BYTES; the tests use a small one.
    heap_flags = [*library_flags, f'-DUDONLIBC_HEAP_BYTES={HEAP_BYTES}']
    for source in args.heap_source:
        objects.append(output / f'heap-{Path(source).stem}{extension}')
        run([args.clang, *heap_flags, '-c',
             root / 'libraries/udonlibc' / source, '-o', objects[-1]])
    tests = []
    for module in MODULES:
        tests.append(output / f'udonlibc_{module}{extension}')
        run([args.clang, *heap_flags, '-c',
             root / f'tests/infrastructure/runtime/udonlibc_{module}.c', '-o', tests[-1]])
    main_object = output / f'udonlibc_main{extension}'
    run([args.clang, *runtime, '-std=c11', '-c',
         root / 'tests/infrastructure/runtime/udonlibc_main.c', '-o', main_object])
    run_tests(args.clang, runtime, output / 'udonlibc-native',
              [main_object, *tests, *objects], MODULES)

    # The stdio buffer backend (UdonLibC::stdio_buffer) defines the stdio
    # hooks like udonlibc_stdio.c, so it gets its own executable. It is Host
    # C that uses the UdonCL headers, and its test uses a small capacity.
    buffer_flags = [*library_flags, f'-I{root / "include"}',
                    '-DUDONLIBC_STDIO_BUFFER_BYTES=8']
    buffer_objects = []
    for source in args.stdio_buffer_source:
        buffer_objects.append(output / f'buffer-{Path(source).stem}{extension}')
        run([args.clang, *buffer_flags, '-c',
             root / 'libraries/udonlibc' / source, '-o', buffer_objects[-1]])
    buffer_test = output / f'udonlibc_stdio_buffer{extension}'
    run([args.clang, *buffer_flags, '-c',
         root / 'tests/infrastructure/runtime/udonlibc_stdio_buffer.c', '-o', buffer_test])
    buffer_main = output / f'udonlibc_main_stdio_buffer{extension}'
    run([args.clang, *runtime, '-std=c11', '-DUDONLIBC_STDIO_BUFFER_MAIN',
         '-c', root / 'tests/infrastructure/runtime/udonlibc_main.c', '-o', buffer_main])
    run_tests(args.clang, runtime, output / 'udonlibc-native-stdio-buffer',
              [buffer_main, buffer_test, *buffer_objects, *objects],
              ['stdio_buffer'])

    # The Debug.Log backend (UdonLibC::stdio_debuglog) defines the hooks as
    # well, so it gets a third executable, with lines of 8 bytes. Its test
    # defines udonStringFromUtf16 and udonDebugLog*, which <udoncl/debug.h>
    # only declares natively, to record the messages.
    debuglog_flags = [*library_flags, f'-I{root / "include"}',
                      '-DUDONLIBC_STDIO_DEBUGLOG_LINE_BYTES=8']
    debuglog_objects = []
    for source in args.stdio_debuglog_source:
        debuglog_objects.append(
            output / f'debuglog-{Path(source).stem}{extension}')
        run([args.clang, *debuglog_flags, '-c',
             root / 'libraries/udonlibc' / source, '-o', debuglog_objects[-1]])
    debuglog_test = output / f'udonlibc_stdio_debuglog{extension}'
    run([args.clang, *debuglog_flags, '-c',
         root / 'tests/infrastructure/runtime/udonlibc_stdio_debuglog.c', '-o',
         debuglog_test])
    debuglog_main = output / f'udonlibc_main_stdio_debuglog{extension}'
    run([args.clang, *runtime, '-std=c11', '-DUDONLIBC_STDIO_DEBUGLOG_MAIN',
         '-c', root / 'tests/infrastructure/runtime/udonlibc_main.c', '-o', debuglog_main])
    run_tests(args.clang, runtime, output / 'udonlibc-native-stdio-debuglog',
              [debuglog_main, debuglog_test, *debuglog_objects, *objects],
              ['stdio_debuglog'])


def run_tests(clang, runtime, executable, objects, modules):
    if sys.platform == 'win32':
        executable = executable.with_suffix('.exe')
    # The native math assertions use the system libm as their reference.
    math_library = ['-lm'] if sys.platform.startswith('linux') else []
    run([clang, *runtime, *objects, '-o', executable, *math_library])
    result = subprocess.run([str(executable)], text=True, capture_output=True)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    assert result.returncode == 0, result.returncode
    for module in modules:
        assert f'udonlibc_{module}=passed' in result.stdout, result.stdout


if __name__ == '__main__':
    main()
