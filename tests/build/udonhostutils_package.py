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
    # The UdonHostUtils headers are not among the UdonCL headers of every
    # Host.
    assert not (install / 'include/udonhost').exists()
    run([
        args.cmake, '-S', root / 'tests/build/udonhostutils_package', '-B',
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
    check_linked(artifact, UTF_LINKED, UTF_UNUSED)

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
