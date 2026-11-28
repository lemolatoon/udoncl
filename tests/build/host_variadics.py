"""Compile variadic Host C and run its Udon assembly.

vrc-lower-host-variadics gives each variadic function a pointer to its
caller's argument buffer in the raw heap. This test compiles variadic C
functions (int, long long and pointer arguments, a promoted char, a loop
over va_arg, a va_list forwarded to another function and va_copy) through
the real pipeline, evaluates the exported Udon assembly for several
arguments with the interpreter of udon_uasm.py, and compares the results
with the C semantics.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from udon_uasm import HOST_FLAGS, Program, signed

HOST = '''\
#include <stdarg.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_variadics");

/* Unsigned arithmetic wraps like the expected values, without signed
   overflow. */
int sum(int n, ...) {
  va_list ap;
  va_start(ap, n);
  unsigned total = 0;
  for (int i = 0; i < n; ++i)
    total += (unsigned)va_arg(ap, int);
  va_end(ap);
  return (int)total;
}

long long sum_long(int n, ...) {
  va_list ap;
  va_start(ap, n);
  unsigned long long total = 0;
  for (int i = 0; i < n; ++i)
    total += (unsigned long long)va_arg(ap, long long);
  va_end(ap);
  return (long long)total;
}

int sum_pointed(int n, ...) {
  va_list ap;
  va_start(ap, n);
  unsigned total = 0;
  for (int i = 0; i < n; ++i)
    total += (unsigned)*va_arg(ap, const int *);
  va_end(ap);
  return (int)total;
}

/* A weighted sum that reads its arguments from a va_list it is given. */
int vsum(int n, va_list ap) {
  unsigned total = 0;
  for (int i = 0; i < n; ++i)
    total = total * 10u + (unsigned)va_arg(ap, int);
  return (int)total;
}

int forward(int n, ...) {
  va_list ap;
  va_start(ap, n);
  int total = vsum(n, ap);
  va_end(ap);
  return total;
}

/* va_copy keeps the position: both lists read the same arguments. */
int twice(int n, ...) {
  va_list ap, aq;
  va_start(ap, n);
  unsigned first = (unsigned)va_arg(ap, int);
  va_copy(aq, ap);
  unsigned rest = (unsigned)vsum(n - 1, ap);
  unsigned again = (unsigned)vsum(n - 1, aq);
  va_end(aq);
  va_end(ap);
  return (int)(first * 1000000u + rest * 1000u + again);
}

/* Slots of every size in one call: int, long long, pointer, int. */
int mixed(int n, ...) {
  va_list ap;
  va_start(ap, n);
  unsigned c = (unsigned)va_arg(ap, int);
  unsigned long long wide = (unsigned long long)va_arg(ap, long long);
  const int *p = va_arg(ap, const int *);
  unsigned last = (unsigned)va_arg(ap, int);
  va_end(ap);
  return (int)((unsigned)n + c + (unsigned)(wide >> 32) * 3u +
               (unsigned)wide * 5u + (unsigned)*p * 7u + last * 11u);
}

static long long high_and_triple(int a, int b) {
  return sum_long(2, (long long)((unsigned long long)(unsigned)a << 32),
                  (long long)b * 3);
}

UDONCL_EXPORT int sum3(int a, int b, int c) { return sum(3, a, b, c); }
UDONCL_EXPORT int sum_none(int a) { return sum(0) + a; }
UDONCL_EXPORT int sum_chars(int a, int b) {
  return sum(2, (signed char)a, (unsigned char)b);
}
UDONCL_EXPORT int sum_long_high(int a, int b) {
  return (int)(high_and_triple(a, b) >> 32);
}
UDONCL_EXPORT int sum_long_low(int a, int b) {
  return (int)high_and_triple(a, b);
}
UDONCL_EXPORT int sum_pointed2(int a, int b) {
  int x = a, y = b;
  return sum_pointed(2, &x, &y);
}
UDONCL_EXPORT int forward3(int a, int b, int c) {
  return forward(3, a, b, c);
}
UDONCL_EXPORT int copied(int a, int b) {
  return twice(3, a, b, (int)((unsigned)a + (unsigned)b));
}
UDONCL_EXPORT int mixed4(int a, int b) {
  int x = (int)((unsigned)a - (unsigned)b);
  return mixed(1, (signed char)a,
               (long long)(((unsigned long long)(unsigned)b << 32) +
                           (unsigned)a),
               &x, b);
}
'''


def wrap(value):
    return signed(value, 32)


def weighted(*values):
    total = 0
    for value in values:
        total = total * 10 + value
    return total


def high_and_triple(a, b):
    return ((a & 0xFFFFFFFF) << 32) + b * 3


def mixed(a, b):
    wide = (b & 0xFFFFFFFF) << 32 | (a & 0xFFFFFFFF)
    return wrap(1 + signed(a, 8) + (wide >> 32) * 3 + wide * 5 +
                (a - b) * 7 + b * 11)


# The C value of each export.
EXPECTED = {
    'sum3': lambda a, b, c: wrap(a + b + c),
    'sum_none': lambda a: a,
    'sum_chars': lambda a, b: wrap(signed(a, 8) + (b & 0xFF)),
    'sum_long_high': lambda a, b: wrap(high_and_triple(a, b) >> 32),
    'sum_long_low': lambda a, b: wrap(high_and_triple(a, b)),
    'sum_pointed2': lambda a, b: wrap(a + b),
    'forward3': lambda a, b, c: wrap(weighted(a, b, c)),
    'copied': lambda a, b: wrap(a * 1000000 + weighted(b, a + b) * 1001),
    'mixed4': mixed,
}

ARGUMENTS = [0, 1, -1, 7, 100, 127, 128, 200, 255, 300, -100, 65535,
             2147483647, -2147483648]
# Each export is called with every first argument and these others.
OTHER_ARGUMENTS = [0, 3, -7, 255, 1000, -2147483648]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', required=True)
    parser.add_argument('--clang', required=True)
    parser.add_argument('--include', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    compiler = Path(args.compiler).resolve()
    clang = Path(args.clang).resolve()
    include = Path(args.include).resolve()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    source = output / 'variadics.c'
    source.write_text(HOST, encoding='utf-8')
    module = output / 'variadics.bc'
    subprocess.run([
        str(clang), *HOST_FLAGS, str(source), f'-I{include}', '-o',
        str(module),
    ], check=True)
    artifact = output / 'artifact'
    result = subprocess.run([
        str(compiler), '--emit-unity-library-bundle', '--host-llvm',
        str(module), '-o', str(artifact),
    ], text=True, capture_output=True)
    assert result.returncode == 0, (result.stdout, result.stderr)

    manifest = json.loads((artifact / 'manifest.json').read_text(
        encoding='utf-8'))
    program = Program(
        (artifact / 'host.uasm').read_text(encoding='utf-8'),
        manifest['program']['raw_heap_slot'],
        (artifact / manifest['program']['raw_heap_initializer']).read_bytes())
    exports = {export['c_symbol']: export for export in manifest['exports']}
    assert set(exports) == set(EXPECTED), sorted(exports)
    failures = []
    for symbol, expected in EXPECTED.items():
        export = exports[symbol]
        parameters = export['parameters']
        calls = [(argument,) for argument in ARGUMENTS]
        for _ in parameters[1:]:
            calls = [call + (other,) for call in calls
                     for other in OTHER_ARGUMENTS]
        for arguments in calls:
            heap = program.initial_heap()
            for parameter, argument in zip(parameters, arguments):
                heap[parameter['heap_slot']] = argument
            program.run(export['udon_event'], heap)
            actual = heap[export['result']['heap_slot']]
            if actual != expected(*arguments):
                call = ', '.join(str(argument) for argument in arguments)
                failures.append(
                    f'{symbol}({call}) = {actual}, '
                    f'expected {expected(*arguments)}')
    assert not failures, '\n'.join(failures[:40])
    print('host_variadics=valid')


if __name__ == '__main__':
    main()
