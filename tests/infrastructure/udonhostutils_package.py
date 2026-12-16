"""Build a Unity library whose Host C uses the helpers of the installed
UdonHostUtils package (UdonHostUtils::utils) and check what udonclc
linked."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess

# The helpers utf_host.c calls, which udonclc links from the UdonHostUtils
# link library, and those it does not call.
UTF_EXPORTS = ['RoundTrip', 'CodePoints']
UTF_LINKED = ['udonUtf8Encode', 'udonUtf8ToUtf16', 'udonUtf16Decode',
              'udonUtf8CodePointCount']
UTF_UNUSED = ['udonUtf8Decode', 'udonUtf16Encode', 'udonUtf16ToUtf8',
              'udonUtf16CodePointCount']
# The bridges array_host.c calls. udonStringToUtf8 converts like
# udonUtf16ToUtf8 but reads the units of the string.
ARRAY_EXPORTS = ['EchoText', 'CopyValues', 'WriteBytes']
ARRAY_LINKED = ['udonStringToUtf8', 'udonInt32ArrayWriteUtf16',
                'udonInt32ArrayRead', 'udonInt32ArrayWrite',
                'udonInt32ArrayWriteBytes']
ARRAY_UNUSED = ['udonInt32ArrayReadBytes', 'udonStringToUtf16',
                'udonUtf16ToUtf8', 'udonUtf8ToUtf16']
# The Udon externs of the int[] and string accessors the bridges call.
ARRAY_EXTERNS = [
    'SystemInt32Array.__get_Length__SystemInt32',
    'SystemInt32Array.__Get__SystemInt32__SystemInt32',
    'SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid',
    'SystemString.__get_Length__SystemInt32',
    'SystemString.__ToCharArray__SystemInt32_SystemInt32__SystemCharArray',
]

# udonSortInt32 sorts Host memory in place with System.Array.Sort(Array,
# int, int) on the raw heap; udonSortFloat sorts through it.
SORT_EXTERN = ('EXTERN, "SystemArray.__Sort__SystemArray_SystemInt32_'
               'SystemInt32__SystemVoid"')
SORTS = ['udonSortInt32', 'udonSortFloat']


def run(command, **kwargs):
    return subprocess.run([str(item) for item in command], **kwargs)


def check_exports(uasm, exports):
    for export in exports:
        # An export without parameters has no __<n>_ prefix.
        assert re.search(rf'^\s*\.export (?:__\d+_)?{export}$', uasm,
                         re.M), (export, uasm)


def check_linked(artifact, linked, unused):
    recovered = (artifact / 'frontend.recovered.mlir').read_text(
        encoding='utf-8')
    functions = set(re.findall(r'func\.func (?:private )?@([A-Za-z_0-9]+)',
                               recovered))
    for name in linked:
        assert name in functions, (name, sorted(functions))
    for name in unused:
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
    library = install / 'share/udonhostutils/udonhostutils.mlirbc'
    assert library.read_bytes().startswith(b'ML\xefR'), library
    assert (install / 'share/udonhostutils/include/udonhost/utf.h').exists()
    assert (install / 'share/udonhostutils/include/udonhost/array.h').exists()
    # The UdonHostUtils headers are not among the UdonCL headers of every
    # Host.
    assert not (install / 'include/udonhost').exists()
    run([
        args.cmake, '-S', root / 'tests/infrastructure/udonhostutils_package', '-B',
        consumer, '-G', args.generator,
        f'-DCMAKE_MAKE_PROGRAM={args.make_program}',
        f'-DUdonCL_DIR={install / "lib/cmake/UdonCL"}',
        f'-DUdonHostUtils_DIR={install / "lib/cmake/UdonHostUtils"}',
        f'-DUDONCL_CLANG_EXECUTABLE={Path(args.clang).resolve()}',
        f'-DUDONCL_LLVM_LINK_EXECUTABLE={Path(args.llvm_link).resolve()}',
    ], check=True)

    # The UTF helpers on Host memory: only the helpers the Host calls are
    # linked and raised.
    run([args.cmake, '--build', consumer, '--target', 'utf_unity'],
        check=True)
    artifact = consumer / 'udoncl' / 'utf_unity' / 'artifact'
    check_exports((artifact / 'host.uasm').read_text(encoding='utf-8'),
                  UTF_EXPORTS)
    check_linked(artifact, UTF_LINKED, [*UTF_UNUSED, *SORTS])
    assert SORT_EXTERN not in (artifact / 'host.uasm').read_text(
        encoding='utf-8')

    # The bridges to the Udon int[] and string of an export call their
    # externs; only the bridges the Host calls are linked.
    run([args.cmake, '--build', consumer, '--target', 'array_unity'],
        check=True)
    artifact = consumer / 'udoncl' / 'array_unity' / 'artifact'
    uasm = (artifact / 'host.uasm').read_text(encoding='utf-8')
    check_exports(uasm, ARRAY_EXPORTS)
    for name in ARRAY_EXTERNS:
        assert f'EXTERN, "{name}"' in uasm, (name, uasm)
    check_linked(artifact, ARRAY_LINKED, [*ARRAY_UNUSED, *SORTS])
    assert SORT_EXTERN not in uasm, uasm

    # The sorts hand the raw heap itself, the word index of the values and
    # the count to System.Array.Sort. Only the sorts the Host calls are
    # linked.
    for unity, linked, unused in [
            ('sort_int_unity', ['udonSortInt32'], ['udonSortFloat']),
            ('sort_float_unity', SORTS, [])]:
        run([args.cmake, '--build', consumer, '--target', unity], check=True)
        artifact = consumer / 'udoncl' / unity / 'artifact'
        uasm = (artifact / 'host.uasm').read_text(encoding='utf-8')
        check_exports(uasm, ['SortValues'])
        lines = [line.strip() for line in uasm.splitlines()]
        assert lines.count(SORT_EXTERN) == 1, (unity, uasm)
        sort = lines.index(SORT_EXTERN)
        assert lines[sort - 3] == 'PUSH, __vrc_raw_heap', lines[sort - 4:sort]
        assert re.search(r'^\s*__vrc_raw_heap: %SystemInt32Array, null$',
                         uasm, re.M), uasm
        check_linked(artifact, linked, unused)

    # A Host library that does not link UdonHostUtils::utils does not see
    # the UdonHostUtils headers.
    plain = run([args.cmake, '--build', consumer, '--target', 'plain_unity'],
                text=True, capture_output=True)
    assert plain.returncode != 0, plain.stdout
    assert "'udonhost/utf.h' file not found" in plain.stdout + plain.stderr, (
        plain.stdout, plain.stderr)
    print('udonhostutils_package=passed')


if __name__ == '__main__':
    main()
