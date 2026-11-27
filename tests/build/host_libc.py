"""Compile Host C that uses C library names and check the Udon assembly."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess

# The Host flags of udoncl_add_host_library (UdonCLConfig.cmake).
HOST_FLAGS = [
    '-target', 'spir-unknown-unknown', '-x', 'c', '-std=c11', '-nostdlibinc',
    '-Xclang', '-fdefault-calling-conv=cdecl', '-O1', '-fno-inline',
    '-fno-discard-value-names', '-fomit-frame-pointer', '-ffp-contract=off',
    '-emit-llvm', '-c',
]

# Without -ffreestanding Clang gives the definition of a known C library name
# and the calls to it the spir_func calling convention.
STRLEN_HOST = '''\
#include <stddef.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_strlen");

size_t strlen(const char *text) {
  size_t length = 0;
  while (text[length])
    ++length;
  return length;
}

static char buffer[4];

UDONCL_EXPORT int measure(int first) {
  buffer[0] = (char)first;
  buffer[1] = 'b';
  buffer[2] = 0;
  return (int)strlen(buffer);
}
'''


class Harness:
    def __init__(self, args):
        self.compiler = Path(args.compiler).resolve()
        self.clang = Path(args.clang).resolve()
        self.include = Path(args.include).resolve()
        self.output = Path(args.output).resolve()

    def host(self, name, source):
        path = self.output / f'{name}.c'
        path.write_text(source, encoding='utf-8')
        module = self.output / f'{name}.bc'
        subprocess.run([
            str(self.clang), *HOST_FLAGS, str(path), f'-I{self.include}',
            '-o', str(module),
        ], check=True)
        return module

    def compile(self, name, *arguments):
        artifact = self.output / f'{name}-artifact'
        result = subprocess.run([
            str(self.compiler), '--emit-unity-library-bundle',
            *map(str, arguments), '-o', str(artifact),
        ], text=True, capture_output=True)
        return artifact, result

    def uasm(self, name, *arguments):
        artifact, result = self.compile(name, *arguments)
        assert result.returncode == 0, (name, result.stdout, result.stderr)
        return (artifact / 'host.uasm').read_text(encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', required=True)
    parser.add_argument('--clang', required=True)
    parser.add_argument('--include', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    harness = Harness(args)
    if harness.output.exists():
        shutil.rmtree(harness.output)
    harness.output.mkdir(parents=True)

    # A Host may define and call a C library name itself.
    strlen_host = harness.host('strlen', STRLEN_HOST)
    uasm = harness.uasm('strlen', '--host-llvm', strlen_host)
    assert re.search(r'^\s*\.export __\d+_Measure$', uasm, re.M), uasm


if __name__ == '__main__':
    main()
