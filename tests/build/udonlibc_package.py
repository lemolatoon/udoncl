"""Build a Unity library whose Host C uses the C library of the installed
UdonLibC package (UdonLibC::libc) and check what udonclc linked."""

import argparse
from pathlib import Path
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


def run(command, **kwargs):
    return subprocess.run([str(item) for item in command], **kwargs)


def check_artifact(artifact):
    uasm = (artifact / 'host.uasm').read_text(encoding='utf-8')
    for export in EXPORTS:
        assert re.search(rf'^\s*\.export __\d+_{export}$', uasm, re.M), (
            export, uasm)
    for name in MATH_EXTERNS:
        assert f'EXTERN, "{name}"' in uasm, (name, uasm)
    assert 'UnityEngineMathf.__Abs__' not in uasm, uasm
    # ldiv and lldiv divide 64-bit integers.
    assert ('SystemInt64.__op_Division__SystemInt64_SystemInt64__SystemInt64'
            in uasm), uasm
    # Only the library functions the Host calls are linked and raised.
    recovered = (artifact / 'frontend.recovered.mlir').read_text(
        encoding='utf-8')
    functions = set(re.findall(r'func\.func (?:private )?@([A-Za-z_0-9]+)',
                               recovered))
    for name in LINKED:
        assert name in functions, (name, sorted(functions))
    for name in UNUSED:
        assert name not in functions, (name, sorted(functions))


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
