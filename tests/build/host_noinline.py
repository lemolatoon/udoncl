"""Compile Host C with UDONCL_NOINLINE functions and run its Udon assembly.

The Host optimizer inlines every synchronous Host call except a call of a
function the source marks UDONCL_NOINLINE (<udoncl/export.h>), which stays
one Udon body that each call site jumps to and returns from. This test
compiles marked functions called from several sites (one that calls another
marked function, one that writes through a pointer to a caller's local or a
global, and one that reads a va_list of its variadic callers) and an
unmarked helper, checks that each marked body is emitted once and the
unmarked helper once per call site, and evaluates the exports with the
interpreter of udon_uasm.py against the C semantics. A marked function of a
Host link library is kept out of line too.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from udon_uasm import HOST_FLAGS, Program, signed, typed_heap_images
from unity_artifact import compile_unity_artifact

HOST = '''\
#include <stdarg.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_noinline");

/* Marked: one body however many sites call it. Its unsigned division is
   the only one in the program. */
UDONCL_NOINLINE int mix(int a, int b) {
  unsigned h = (unsigned)a;
  unsigned d = ((unsigned)b & 0xFFu) | 1u;
  for (int i = 0; i < 3; ++i)
    h = h * 31u + h / d + (unsigned)i;
  return (int)h;
}

/* A marked function that calls another one twice. */
UDONCL_NOINLINE int mix_both(int a, int b) {
  return (int)((unsigned)mix(a, b) + (unsigned)mix(b, a) * 7u);
}

/* Marked, through a pointer into the memory of its caller. */
UDONCL_NOINLINE void add_into(int *total, int value) {
  *total = (int)((unsigned)*total * 3u + (unsigned)value);
}

/* Marked, over the va_list of a variadic caller. */
UDONCL_NOINLINE int vweigh(int n, va_list ap) {
  unsigned total = 0;
  for (int i = 0; i < n; ++i)
    total = total * 10u + (unsigned)va_arg(ap, int);
  return (int)total;
}

int weigh(int n, ...) {
  va_list ap;
  va_start(ap, n);
  int total = vweigh(n, ap);
  va_end(ap);
  return total;
}

int weigh_after(int skip, int n, ...) {
  va_list ap;
  va_start(ap, n);
  int total = vweigh(n, ap);
  va_end(ap);
  return (int)((unsigned)total + (unsigned)skip);
}

/* Unmarked: inlined at each of its two call sites. Its remainder (a signed
   division) is the only signed division in the program. */
int rem(int a, int b) { return a % ((b & 0xFF) | 1); }

static int global_total;

UDONCL_EXPORT int first(int a, int b) {
  return (int)((unsigned)mix(a, b) + (unsigned)rem(a, b));
}
UDONCL_EXPORT int second(int a, int b) {
  return (int)((unsigned)mix(b, a) - (unsigned)rem(b, a));
}
UDONCL_EXPORT int both(int a, int b) { return mix_both(a, b); }
UDONCL_EXPORT int pointers(int a, int b) {
  int total = a;
  add_into(&total, b);
  add_into(&total, a);
  return total;
}
UDONCL_EXPORT int globals(int a, int b) {
  global_total = b;
  add_into(&global_total, a);
  return global_total;
}
UDONCL_EXPORT int weighed(int a, int b) {
  return (int)((unsigned)weigh(3, a, b, 4) +
               (unsigned)weigh_after(a, 2, b, a));
}
'''

U32 = 0xFFFFFFFF


def mix(a, b):
    h = a & U32
    d = (b & 0xFF) | 1
    for i in range(3):
        h = (h * 31 + h // d + i) & U32
    return signed(h, 32)


def rem(a, b):
    divisor = (b & 0xFF) | 1
    magnitude = abs(a) % divisor
    return magnitude if a >= 0 else -magnitude


def add_into(total, value):
    return signed(total * 3 + value, 32)


def weigh(*values):
    total = 0
    for value in values:
        total = (total * 10 + value) & U32
    return total


EXPECTED = {
    'first': lambda a, b: signed(mix(a, b) + rem(a, b), 32),
    'second': lambda a, b: signed(mix(b, a) - rem(b, a), 32),
    'both': lambda a, b: signed(mix(a, b) + mix(b, a) * 7, 32),
    'pointers': lambda a, b: add_into(add_into(a, b), a),
    'globals': lambda a, b: add_into(b, a),
    'weighed': lambda a, b: signed(
        weigh(a, b, 4) + weigh(b, a) + a, 32),
}

ARGUMENTS = [0, 1, -1, 7, 100, 255, 256, -100, 65535, 2147483647,
             -2147483648]


LIBRARY = """\
#include <udoncl/export.h>

/* Marked in a Host link library: the mark is kept until it is linked. */
UDONCL_NOINLINE int mix(int a, int b) {
  unsigned h = (unsigned)a;
  unsigned d = ((unsigned)b & 0xFFu) | 1u;
  for (int i = 0; i < 3; ++i)
    h = h * 31u + h / d + (unsigned)i;
  return (int)h;
}
"""

LINKED_HOST = """\
#include <udoncl/export.h>

UDONCL_PROGRAM("host_noinline_linked");

int mix(int a, int b);

UDONCL_EXPORT int first(int a, int b) { return mix(a, b); }
UDONCL_EXPORT int second(int a, int b) { return mix(b, a); }
"""

LINKED_EXPECTED = {
    'first': mix,
    'second': lambda a, b: mix(b, a),
}


def compile_c(args, output, name, text):
    source = output / f'{name}.c'
    source.write_text(text, encoding='utf-8')
    module = output / f'{name}.bc'
    subprocess.run([
        str(Path(args.clang).resolve()), *HOST_FLAGS, str(source),
        f'-I{Path(args.include).resolve()}', '-o', str(module),
    ], check=True)
    return module


def run_compiler(args, *arguments):
    result = subprocess.run([
        str(Path(args.compiler).resolve()), *map(str, arguments),
    ], text=True, capture_output=True)
    assert result.returncode == 0, (result.stdout, result.stderr)


def compile_program(args, output, name, text, link_libraries=()):
    """Compiles the Host C `text` and returns its Udon program, manifest and
    assembly text."""
    module = compile_c(args, output, name, text)
    artifact = output / name
    result = compile_unity_artifact(
        Path(args.compiler).resolve(), artifact, '--host-llvm', module,
        *(item for library in link_libraries for item in ('--host-link-library', library)),
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    manifest = json.loads((artifact / 'manifest.json').read_text(
        encoding='utf-8'))
    assembly = (artifact / 'host.uasm').read_text(encoding='utf-8')
    initializer = manifest['program'].get('raw_heap_initializer')
    program = Program(
        assembly, manifest['program'].get('raw_heap_slot'),
        (artifact / initializer).read_bytes() if initializer else b'',
        typed_heap_images(artifact, manifest))
    return program, manifest, assembly


def externs(assembly, owner, operator):
    return assembly.count(f'EXTERN, "{owner}.__op_{operator}__')


def check(program, manifest, expected):
    """Runs every export of `expected` for each pair of ARGUMENTS and
    compares the results with `expected`."""
    exports = {export['c_symbol']: export for export in manifest['exports']}
    assert set(expected) == set(exports), sorted(exports)
    failures = []
    for symbol, value in expected.items():
        export = exports[symbol]
        for a in ARGUMENTS:
            for b in ARGUMENTS:
                heap = program.initial_heap()
                for parameter, argument in zip(export['parameters'], (a, b)):
                    heap[parameter['heap_slot']] = argument
                program.run(export['udon_event'], heap)
                actual = heap[export['result']['heap_slot']]
                if actual != value(a, b):
                    failures.append(f'{symbol}({a}, {b}) = {actual}, '
                                    f'expected {value(a, b)}')
    assert not failures, '\n'.join(failures[:40])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', required=True)
    parser.add_argument('--clang', required=True)
    parser.add_argument('--include', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    # One body of each marked function; the unmarked one at each site.
    program, manifest, assembly = compile_program(args, output, 'host', HOST)
    assert externs(assembly, 'SystemUInt32', 'Division') == 1, (
        'UDONCL_NOINLINE mix was inlined')
    assert externs(assembly, 'SystemInt32', 'Division') == 2, (
        'the unmarked rem was not inlined at each call site')
    assert 'JUMP_INDIRECT' in assembly, 'no marked function was called'
    check(program, manifest, EXPECTED)

    # The same from a Host link library.
    library = output / 'library.mlirbc'
    run_compiler(args, '--emit-host-link-library', '--host-llvm',
                 compile_c(args, output, 'library', LIBRARY), '-o', library)
    program, manifest, assembly = compile_program(
        args, output, 'linked', LINKED_HOST, [library])
    assert externs(assembly, 'SystemUInt32', 'Division') == 1, (
        'UDONCL_NOINLINE mix of the link library was inlined')
    check(program, manifest, LINKED_EXPECTED)
    print('host_noinline=valid')


if __name__ == '__main__':
    main()
