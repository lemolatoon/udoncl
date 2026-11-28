"""Build a Unity library whose Host C uses the C library of the installed
UdonLibC package (UdonLibC::libc) and check what udonclc linked."""

import argparse
from pathlib import Path
import json
import re
import shutil
import subprocess

# The library functions the Host calls and udonclc links from the UdonLibC
# link library. memmove is a call of the library memmove after the libcall
# intrinsic rewrite; memset and memcpy are LLVM intrinsics that udonclc
# raises natively, so the library definitions are not linked. <ctype.h>
# defines its functions as extern inline functions (_PICOLIBC_CTYPE_SMALL),
# so host.c inlines them; library_calls.c calls the library definitions.
LINKED = [
    'strlen', 'strnlen', 'strcmp', 'strncmp', 'strcpy', 'strncpy', 'strcat',
    'strchr', 'strstr', 'strspn', 'strtok_r', '__strtok_r', 'memchr',
    'memmove',
    'isalnum', 'isalpha', 'isblank', 'iscntrl', 'isdigit', 'isgraph',
    'islower', 'isprint', 'ispunct', 'isspace', 'isupper', 'isxdigit',
    'tolower', 'toupper',
    'div', 'ldiv', 'lldiv',
    # <stdlib.h> conversions and pseudo-random numbers: strtol, strtoll,
    # strtoul and strtoull divide, shift and check overflow in 64 bits; rand
    # and srand are random and srandom.
    'atoi', 'atol', 'atoll', 'strtol', 'strtoll', 'strtoul', 'strtoull',
    'rand', 'srand', 'random', 'srandom', 'rand_r',
    # <math.h>: Udon extern stubs (MATH_EXTERNS) and C implementations.
    'sqrtf', 'expf', 'logf', 'log10f', 'powf', 'sinf', 'cosf', 'tanf',
    'asinf', 'acosf', 'atanf', 'atan2f', 'floorf', 'ceilf', 'rintf', 'exp2f',
    'log2f', 'truncf', 'roundf', 'modff', 'fminf', 'fmaxf', 'copysignf',
    'fmaf', 'fmodf', 'ldexpf', 'frexpf', '__fpclassifyf',
]
# The UnityEngineMathf externs of the math.h stubs the Host calls. fabsf is
# expanded natively. Mathf.Round rounds halfway cases to even, so it is rintf;
# roundf rounds them away from zero in C.
MATHF = 'UnityEngineMathf.__{}__SystemSingle{}__SystemSingle'
MATH_EXTERNS = [
    MATHF.format(name, '') for name in [
        'Sqrt', 'Exp', 'Log', 'Log10', 'Sin', 'Cos', 'Tan', 'Asin', 'Acos',
        'Atan', 'Floor', 'Ceil', 'Round']
] + [
    MATHF.format(name, '_SystemSingle') for name in ['Pow', 'Atan2', 'Log']
]
# Clang emits the builtin abs, labs and llabs as llvm.abs, which udonclc
# expands natively, so the library definitions are not linked either.
UNUSED = [
    'memcpy', 'memset', 'memcmp', 'strncat', 'strrchr', 'strcspn', 'strpbrk',
    'abs', 'labs', 'llabs',
]
EXPORTS = [
    'Measure', 'Compare', 'Search', 'Tokens', 'Classify', 'Convert',
    'LibraryClassify', 'LibraryConvert', 'Divide', 'ErrorNumber', 'Magnitude',
    'Parse', 'RandomNumber', 'Externs', 'Implemented', 'ClassifyFloat',
    'Constants',
]

# <stdio.h> over the Host's own udonlibc_write and udonlibc_read
# (stdio_hook.c). Only the stdio functions the Host calls are linked. The
# Host defines no udonlibc_flush, so fflush calls the default of the link
# library.
STDIO_EXPORTS = ['Print', 'Echo', 'SinkByte']
# puts writes its newline with fputc. The streams are reached through
# __udonlibc_stream, and the output goes through the shared primitives
# __udonlibc_write and __udonlibc_put.
STDIO_LINKED = ['puts', 'fputs', 'fputc', 'fwrite', 'fgets', 'clearerr',
                'fflush', 'udonlibc_write', 'udonlibc_read', 'udonlibc_flush',
                'strlen', 'strncpy', '__udonlibc_stream', '__udonlibc_write',
                '__udonlibc_put']
STDIO_UNUSED = ['fread', 'fgetc', 'putc', 'putchar', 'getc', 'getchar',
                'feof', 'ferror']
# malloc, free, calloc and realloc over the arena of UdonLibC::heap, whose
# sbrk (host/heap.c) is Host C; nano-malloc comes from the link library.
MALLOC_EXPORTS = ['Allocate', 'Zeroed', 'Grow', 'Sum']
MALLOC_LINKED = ['malloc', 'free', 'calloc', 'realloc', 'sbrk']
MALLOC_UNUSED = ['cfree', 'strlen']
# The default arena (UDONLIBC_HEAP_BYTES) of a Host that does not set it.
DEFAULT_HEAP_BYTES = 65536
# snprintf of the default printf variant and of the integer variant
# (UdonLibC::printf_int), each over its copy of vfprintf for strings.
PRINTF_LINKED = ['snprintf', 'vsnprintf', '__udonlibc_string_vfprintf',
                 '__dtoa_engine', '__dtox_engine']
PRINTF_INT_LINKED = ['__i_snprintf', '__i_vsnprintf',
                     '__udonlibc_string_i_vfprintf']
# The output primitives of an expanded snprintf(text, n, "%d", x), the same
# in both variants; the other primitives are not linked.
PRINT_LINKED = ['__udonlibc_string_print_int32', '__udonlibc_string_print_end']
PRINT_UNUSED = ['__udonlibc_string_print_int64',
                '__udonlibc_string_print_text', '__udonlibc_print_int32']
# The exports of the stdio buffer backend (UdonLibC::stdio_buffer).
STDIO_BUFFER_EXPORTS = ['UdonlibcStdioDrain', 'UdonlibcStdioPending',
                        'UdonlibcStdioFeed']
# The Debug.Log backend (UdonLibC::stdio_debuglog) defines udonlibc_flush,
# which replaces the default of the link library.
STDIO_DEBUGLOG_LINKED = ['puts', 'fputs', 'fputc', 'putchar', 'fflush',
                         'udonlibc_write', 'udonlibc_flush']
# A line becomes a System.String: a char[] filled from the UTF-16 code units
# in Host memory, then the string of its chars, which Debug.Log (stdout) or
# Debug.LogError (stderr) logs.
STDIO_DEBUGLOG_EXTERNS = [
    'SystemCharArray.__ctor__SystemInt32__SystemCharArray',
    'SystemCharArray.__Set__SystemInt32_SystemChar__SystemVoid',
    'SystemString.__ctor__SystemCharArray_SystemInt32_SystemInt32__'
    'SystemString',
    'UnityEngineDebug.__Log__SystemObject__SystemVoid',
    'UnityEngineDebug.__LogError__SystemObject__SystemVoid',
]


def run(command, **kwargs):
    return subprocess.run([str(item) for item in command], **kwargs)


def check_exports(uasm, exports):
    for export in exports:
        # An export without parameters has no __<n>_ prefix.
        assert re.search(rf'^\s*\.export (?:__\d+_)?{export}$', uasm,
                         re.M), (export, uasm)


def recovered_functions(artifact):
    recovered = (artifact / 'frontend.recovered.mlir').read_text(
        encoding='utf-8')
    return set(re.findall(r'func\.func (?:private )?@([A-Za-z_0-9]+)',
                          recovered))


def check_linked(artifact, linked, unused):
    functions = recovered_functions(artifact)
    for name in linked:
        assert name in functions, (name, sorted(functions))
    for name in unused:
        assert name not in functions, (name, sorted(functions))


def raw_heap_bytes(artifact):
    report = json.loads((artifact / 'storage-report.json').read_text(
        encoding='utf-8'))
    return report['raw_heap_bytes']


def check_no_arena(artifact):
    # A Host that links UdonLibC::libc but not UdonLibC::heap has neither
    # sbrk nor the arena of heap.c in its raw heap.
    check_linked(artifact, [], ['malloc', 'free', 'sbrk'])
    recovered = (artifact / 'frontend.recovered.mlir').read_text(
        encoding='utf-8')
    assert f'!llvm.array<{DEFAULT_HEAP_BYTES} x i8>' not in recovered, 'arena'
    assert raw_heap_bytes(artifact) < DEFAULT_HEAP_BYTES, raw_heap_bytes(
        artifact)


def check_artifact(artifact):
    uasm = (artifact / 'host.uasm').read_text(encoding='utf-8')
    check_exports(uasm, EXPORTS)
    for name in MATH_EXTERNS:
        assert f'EXTERN, "{name}"' in uasm, (name, uasm)
    assert 'UnityEngineMathf.__Abs__' not in uasm, uasm
    # ldiv and lldiv divide 64-bit integers.
    assert ('SystemInt64.__op_Division__SystemInt64_SystemInt64__SystemInt64'
            in uasm), uasm
    # Only the library functions the Host calls are linked and raised.
    check_linked(artifact, LINKED, UNUSED)
    check_no_arena(artifact)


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
         install, '--component', 'UdonCLCompiler'], check=True)
    library = install / 'share/udonlibc/udonlibc.mlirbc'
    assert library.read_bytes().startswith(b'ML\xefR'), library
    assert (install / 'share/udonlibc/include/picolibc.h').exists()
    assert (install / 'share/udonlibc/include/string.h').exists()
    # UdonLibC's <stdio.h> replaces Picolibc's.
    assert '_UDONLIBC_STDIO_H_' in (
        install / 'share/udonlibc/include/stdio.h').read_text(encoding='utf-8')
    assert (install / 'share/udonlibc/include/udonlibc/stdio_hooks.h').exists()
    assert (install / 'share/licenses/UdonCL/Picolibc.COPYING').exists()
    # The UdonLibC headers are not among the UdonCL headers of every Host.
    assert not (install / 'include/string.h').exists()
    run([
        args.cmake, '-S', root / 'tests/build/udonlibc_package', '-B',
        consumer, '-G', args.generator,
        f'-DCMAKE_MAKE_PROGRAM={args.make_program}',
        f'-DUdonCL_DIR={install / "lib/cmake/UdonCL"}',
        f'-DUdonLibC_DIR={install / "lib/cmake/UdonLibC"}',
        f'-DUDONCL_CLANG_EXECUTABLE={Path(args.clang).resolve()}',
        f'-DUDONCL_LLVM_LINK_EXECUTABLE={Path(args.llvm_link).resolve()}',
    ], check=True)
    # string_unity links UdonLibC::libc with target_link_libraries;
    # aggregate_unity names it next to its sources in an aggregate.
    for unity in ['string_unity', 'aggregate_unity']:
        run([args.cmake, '--build', consumer, '--target', unity], check=True)
        check_artifact(consumer / 'udoncl' / unity / 'artifact')

    # malloc over arenas of 4096 bytes (UDONLIBC_HEAP_BYTES) and of the
    # default size.
    heap_bytes = {}
    for unity, size in [('malloc_unity', 4096),
                        ('malloc_default_unity', DEFAULT_HEAP_BYTES)]:
        run([args.cmake, '--build', consumer, '--target', unity], check=True)
        artifact = consumer / 'udoncl' / unity / 'artifact'
        check_exports((artifact / 'host.uasm').read_text(encoding='utf-8'),
                      MALLOC_EXPORTS)
        check_linked(artifact, MALLOC_LINKED, MALLOC_UNUSED)
        recovered = (artifact / 'frontend.recovered.mlir').read_text(
            encoding='utf-8')
        assert f'!llvm.array<{size} x i8>' in recovered, ('arena', size)
        heap_bytes[size] = raw_heap_bytes(artifact)
        assert heap_bytes[size] >= size, (size, heap_bytes[size])
    # The arena is the only raw heap that depends on UDONLIBC_HEAP_BYTES.
    assert (heap_bytes[DEFAULT_HEAP_BYTES] - heap_bytes[4096] ==
            DEFAULT_HEAP_BYTES - 4096), heap_bytes
    # malloc without UdonLibC::heap or an sbrk of the Host does not link.
    missing = run([args.cmake, '--build', consumer, '--target',
                   'malloc_missing_unity'], text=True, capture_output=True)
    assert missing.returncode != 0, missing.stdout
    assert ('Unity library helper requires a definition: sbrk'
            in missing.stdout + missing.stderr), (missing.stdout,
                                                  missing.stderr)

    # <stdio.h> with the Host's own hooks.
    run([args.cmake, '--build', consumer, '--target', 'stdio_hook_unity'],
        check=True)
    artifact = consumer / 'udoncl' / 'stdio_hook_unity' / 'artifact'
    check_exports((artifact / 'host.uasm').read_text(encoding='utf-8'),
                  STDIO_EXPORTS)
    check_linked(artifact, STDIO_LINKED, STDIO_UNUSED)
    check_no_arena(artifact)

    # <stdio.h> with the stdio buffer backend: its exports join the Host's,
    # and the Host's definition sets the capacity of its buffers to 1024.
    run([args.cmake, '--build', consumer, '--target', 'stdio_buffer_unity'],
        check=True)
    artifact = consumer / 'udoncl' / 'stdio_buffer_unity' / 'artifact'
    uasm = (artifact / 'host.uasm').read_text(encoding='utf-8')
    check_exports(uasm, ['Print', 'Echo', *STDIO_BUFFER_EXPORTS])
    assert 'SinkByte' not in uasm, uasm
    for name in ['SystemInt32Array.__Get__SystemInt32__SystemInt32',
                 'SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid',
                 'SystemInt32Array.__get_Length__SystemInt32']:
        assert f'EXTERN, "{name}"' in uasm, (name, uasm)
    check_linked(artifact, STDIO_LINKED, STDIO_UNUSED)
    # The buffers are indexed by positions masked with the capacity - 1.
    recovered = (artifact / 'frontend.recovered.mlir').read_text(
        encoding='utf-8')
    assert 'arith.constant 1023 : i32' in recovered, 'capacity'

    # Hooks defined by the Host and by the buffer backend do not link.
    both = run([args.cmake, '--build', consumer, '--target',
                'stdio_both_unity'], text=True, capture_output=True)
    assert both.returncode != 0, both.stdout
    assert ("Linking globals named 'udonlibc_write': symbol multiply "
            'defined' in both.stdout + both.stderr), (both.stdout,
                                                      both.stderr)

    # <stdio.h> with the Debug.Log backend, whose lines are 128 bytes long.
    run([args.cmake, '--build', consumer, '--target', 'stdio_debuglog_unity'],
        check=True)
    artifact = consumer / 'udoncl' / 'stdio_debuglog_unity' / 'artifact'
    uasm = (artifact / 'host.uasm').read_text(encoding='utf-8')
    check_exports(uasm, ['Greet'])
    for export in STDIO_BUFFER_EXPORTS:
        assert export not in uasm, (export, uasm)
    for name in STDIO_DEBUGLOG_EXTERNS:
        assert f'EXTERN, "{name}"' in uasm, (name, uasm)
    assert 'UnityEngineDebug.__LogWarning__' not in uasm, uasm
    check_linked(artifact, STDIO_DEBUGLOG_LINKED, ['fgets', 'fwrite'])
    recovered = (artifact / 'frontend.recovered.mlir').read_text(
        encoding='utf-8')
    assert '!llvm.array<128 x i8>' in recovered, 'line length'
    check_no_arena(artifact)

    # Both backends define the hooks.
    both = run([args.cmake, '--build', consumer, '--target',
                'stdio_backends_unity'], text=True, capture_output=True)
    assert both.returncode != 0, both.stdout
    assert ("Linking globals named 'udonlibc_write': symbol multiply "
            'defined' in both.stdout + both.stderr), (both.stdout,
                                                      both.stderr)

    # <stdio.h> without a provider of udonlibc_write does not link.
    missing = run([args.cmake, '--build', consumer, '--target',
                   'stdio_missing_unity'], text=True, capture_output=True)
    assert missing.returncode != 0, missing.stdout
    assert ('Unity library helper requires a definition: udonlibc_write'
            in missing.stdout + missing.stderr), (missing.stdout,
                                                  missing.stderr)

    # snprintf links the copy of vfprintf for strings and no stdio hook;
    # UdonLibC::printf_int links the integer variant instead, without the
    # float engines. The call with a constant format links only the string
    # output primitives it uses.
    uasm_lines = {}
    for unity, linked, unused in [
            ('printf_unity', PRINTF_LINKED, PRINTF_INT_LINKED),
            ('printf_int_unity', PRINTF_INT_LINKED, PRINTF_LINKED)]:
        run([args.cmake, '--build', consumer, '--target', unity], check=True)
        artifact = consumer / 'udoncl' / unity / 'artifact'
        uasm = (artifact / 'host.uasm').read_text(encoding='utf-8')
        check_exports(uasm, ['FormatNumber', 'FormatWith', 'TextByte'])
        check_linked(artifact,
                     [*linked, *PRINT_LINKED, '__udonlibc_put_string'],
                     [*unused, *PRINT_UNUSED, 'vfprintf', 'udonlibc_write'])
        uasm_lines[unity] = len(uasm.splitlines())
    print(f'printf_uasm_lines={uasm_lines}')

    # A Host library that does not link UdonLibC::libc does not see the
    # UdonLibC headers.
    plain = run([args.cmake, '--build', consumer, '--target', 'plain_unity'],
                text=True, capture_output=True)
    assert plain.returncode != 0, plain.stdout
    assert "'ctype.h' file not found" in plain.stdout + plain.stderr, (
        plain.stdout, plain.stderr)
    print('udonlibc_package=passed')


if __name__ == '__main__':
    main()
