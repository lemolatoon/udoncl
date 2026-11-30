"""Compile variadic Host C and run its Udon assembly.

vrc-lower-host-variadics passes variadic arguments through the va stack, a
SystemInt32Array of its own, and a va_list is a word index into it. This
test compiles variadic C functions (int, long long and pointer arguments, a
promoted char, a loop over va_arg, a va_list forwarded to another function,
va_copy, a va_list kept in a structure and in a global, and a variadic call
inside a variadic function) through the real pipeline, evaluates the
exported Udon assembly for several arguments with the interpreter of
udon_uasm.py, and compares the results with the C semantics. A program
whose varargs are all ints reads them with no raw-heap access at all.

A double variadic argument is the i64 bits of the double: a float promoted
to double, a double constant and a double passed on reach a callee that
truncates them to float or reads their bits, which are checked against the
IEEE widening of special floats (signed zero, subnormals, infinities and
NaNs).
"""

import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess

from udon_uasm import HOST_FLAGS, Program, signed, single, typed_heap_images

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

/* A va_list in memory: a field of a structure the reader is given. */
struct cursor {
  unsigned scale;
  va_list ap;
};

int next_scaled(struct cursor *c) {
  return (int)(c->scale * (unsigned)va_arg(c->ap, int));
}

int scaled(int n, ...) {
  struct cursor c;
  c.scale = 3;
  va_start(c.ap, n);
  unsigned total = 0;
  for (int i = 0; i < n; ++i)
    total = total * 10u + (unsigned)next_scaled(&c);
  va_end(c.ap);
  return (int)total;
}

/* A va_list in a global. */
static va_list saved;

int read_saved(void) { return va_arg(saved, int); }

int via_global(int n, ...) {
  va_list ap;
  va_start(ap, n);
  va_copy(saved, ap);
  va_end(ap);
  unsigned first = (unsigned)read_saved();
  unsigned second = (unsigned)read_saved();
  va_end(saved);
  return (int)(first * 100u + second + (unsigned)n);
}

/* A variadic call inside a variadic function, between two va_args: the
   regions of the two callers do not overlap. */
int outer(int n, ...) {
  va_list ap;
  va_start(ap, n);
  unsigned a = (unsigned)va_arg(ap, int);
  unsigned inner = (unsigned)sum(2, (int)(a + 1u), (int)(a * 2u));
  unsigned b = (unsigned)va_arg(ap, int);
  va_end(ap);
  return (int)(a * 7u + b * 11u + inner + (unsigned)n);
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
UDONCL_EXPORT int scaled2(int a, int b) { return scaled(2, a, b); }
UDONCL_EXPORT int global2(int a, int b) { return via_global(2, a, b); }
UDONCL_EXPORT int nested2(int a, int b) { return outer(2, a, b); }
UDONCL_EXPORT int mixed4(int a, int b) {
  int x = (int)((unsigned)a - (unsigned)b);
  return mixed(1, (signed char)a,
               (long long)(((unsigned long long)(unsigned)b << 32) +
                           (unsigned)a),
               &x, b);
}
'''

# Only int varargs: va_arg is a va stack read and an index increment.
INT_ONLY = '''\
#include <stdarg.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_variadics_int");

int sum(int n, ...) {
  va_list ap;
  va_start(ap, n);
  unsigned total = 0;
  for (int i = 0; i < n; ++i)
    total += (unsigned)va_arg(ap, int);
  va_end(ap);
  return (int)total;
}

UDONCL_EXPORT int sum3(int a, int b, int c) { return sum(3, a, b, c); }
'''

# Floats promoted to double, a double constant and a double passed on.
FLOATS = '''\
#include <stdarg.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_variadics_float");

float average(int n, ...) {
  va_list ap;
  va_start(ap, n);
  float total = 0.0f;
  for (int i = 0; i < n; ++i)
    total += (float)va_arg(ap, double);
  va_end(ap);
  return total / (float)n;
}

/* The bits of a double argument, read through a union as Picolibc does. */
unsigned long long first_bits(int n, ...) {
  va_list ap;
  va_start(ap, n);
  union {
    double d;
    unsigned long long u;
  } v;
  v.d = va_arg(ap, double);
  va_end(ap);
  return v.u ^ (unsigned long long)(unsigned)(n - 1);
}

/* Doubles read from one va_list and passed on to another variadic call. */
float relay(int n, ...) {
  va_list ap;
  va_start(ap, n);
  double first = va_arg(ap, double);
  double second = va_arg(ap, double);
  va_end(ap);
  return average(n, first, second);
}

UDONCL_EXPORT float average2(float a, float b) { return average(2, a, b); }
UDONCL_EXPORT float average3(float a, float b, float c) {
  return average(3, a, b, c);
}
UDONCL_EXPORT float with_constant(float a) { return average(2, 0.25, a); }
UDONCL_EXPORT float relayed(float a, float b) { return relay(2, a, b); }
UDONCL_EXPORT int bits_high(float f) { return (int)(first_bits(1, f) >> 32); }
UDONCL_EXPORT int bits_low(float f) { return (int)first_bits(1, f); }
'''


def float_value(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def double_bits(bits):
    """The bits of the double that the float with `bits` widens to, by the
    IEEE 754 encodings alone."""
    sign = bits >> 31
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    if exponent == 0xFF:
        # An infinity or a (quiet) NaN keeps its payload.
        exponent, mantissa = 0x7FF, mantissa << 29
    elif exponent:
        exponent, mantissa = exponent - 127 + 1023, mantissa << 29
    elif mantissa:
        # A subnormal float is a normal double.
        width = mantissa.bit_length()
        exponent = 1023 + width - 1 - 149
        mantissa = (mantissa << (53 - width)) & ((1 << 52) - 1)
    return sign << 63 | exponent << 52 | mantissa


def average(*values):
    total = 0.0
    for value in values:
        total = single(total + value)
    return single(total / len(values))


# 1.5, -0.0, subnormals, the smallest and largest normal, infinities and
# quiet NaNs.
SPECIAL_FLOATS = [0x3FC00000, 0x80000000, 0x00000000, 0x00000001, 0x00400000,
                  0x807FFFFF, 0x00800000, 0x7F7FFFFF, 0x7F800000, 0xFF800000,
                  0x7FC00000, 0xFFC12345]
# Finite floats whose sums stay finite.
FLOAT_ARGUMENTS = [float_value(bits) for bits in (
    0x00000000, 0x3FC00000, 0xC0100000, 0x00000001, 0x80000000, 0x42C80000,
    0x501502F9, 0x3EAAAAAB)]
FLOAT_EXPECTED = {
    'average2': average,
    'average3': average,
    'with_constant': lambda a: average(0.25, a),
    'relayed': average,
}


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
    'scaled2': lambda a, b: wrap(weighted(3 * a, 3 * b)),
    'global2': lambda a, b: wrap(a * 100 + b + 2),
    'nested2': lambda a, b: wrap(a * 7 + b * 11 + (a + 1) + a * 2 + 2),
    'mixed4': mixed,
}
INT_ONLY_EXPECTED = {'sum3': EXPECTED['sum3']}

ARGUMENTS = [0, 1, -1, 7, 100, 127, 128, 200, 255, 300, -100, 65535,
             2147483647, -2147483648]
# Each export is called with every first argument and these others.
OTHER_ARGUMENTS = [0, 3, -7, 255, 1000, -2147483648]


def compile_program(compiler, clang, include, output, name, text):
    """Compiles the Host C `text` and returns its Udon program, manifest and
    assembly text."""
    source = output / f'{name}.c'
    source.write_text(text, encoding='utf-8')
    module = output / f'{name}.bc'
    subprocess.run([
        str(clang), *HOST_FLAGS, str(source), f'-I{include}', '-o',
        str(module),
    ], check=True)
    artifact = output / name
    result = subprocess.run([
        str(compiler), '--emit-unity-library-bundle', '--host-llvm',
        str(module), '-o', str(artifact),
    ], text=True, capture_output=True)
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


def check(program, manifest, expected, first=ARGUMENTS,
          others=OTHER_ARGUMENTS):
    """Runs the exports of `expected` for every first argument of `first`
    and others of `others`, and compares the results with `expected`."""
    exports = {export['c_symbol']: export for export in manifest['exports']}
    assert set(expected) <= set(exports), sorted(exports)
    failures = []
    for symbol, value in expected.items():
        export = exports[symbol]
        parameters = export['parameters']
        calls = [(argument,) for argument in first]
        for _ in parameters[1:]:
            calls = [call + (other,) for call in calls for other in others]
        for arguments in calls:
            heap = program.initial_heap()
            for parameter, argument in zip(parameters, arguments):
                heap[parameter['heap_slot']] = argument
            program.run(export['udon_event'], heap)
            actual = heap[export['result']['heap_slot']]
            if actual != value(*arguments):
                call = ', '.join(str(argument) for argument in arguments)
                failures.append(
                    f'{symbol}({call}) = {actual}, '
                    f'expected {value(*arguments)}')
    assert not failures, '\n'.join(failures[:40])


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

    # int varargs need no raw heap: va_arg(int) is a __Get of the va stack
    # at the index and an increment, with no byte-to-word shift.
    program, manifest, assembly = compile_program(
        compiler, clang, include, output, 'int_only', INT_ONLY)
    assert 'op_RightShift' not in assembly, 'va_arg(int) shifts an address'
    assert '__vrc_raw_heap' not in assembly, 'int varargs use the raw heap'
    assert '__vrc_va_stack' in assembly, 'int varargs bypass the va stack'
    assert set(INT_ONLY_EXPECTED) == {
        export['c_symbol'] for export in manifest['exports']}
    check(program, manifest, INT_ONLY_EXPECTED)

    program, manifest, assembly = compile_program(
        compiler, clang, include, output, 'variadics', HOST)
    assert set(EXPECTED) == {
        export['c_symbol'] for export in manifest['exports']}
    check(program, manifest, EXPECTED)

    # A double slot is the i64 bits of the double, and SystemDouble is only
    # a transient of the two conversions.
    program, manifest, assembly = compile_program(
        compiler, clang, include, output, 'floats', FLOATS)
    assert '__vrc_raw_heap' not in assembly, 'double varargs use the raw heap'
    for signature in (
            'SystemConvert.__ToDouble__SystemSingle__SystemDouble',
            'SystemBitConverter.__DoubleToInt64Bits__SystemDouble__'
            'SystemInt64',
            'SystemBitConverter.__Int64BitsToDouble__SystemInt64__'
            'SystemDouble',
            'SystemConvert.__ToSingle__SystemDouble__SystemSingle'):
        assert signature in assembly, signature
    check(program, manifest, FLOAT_EXPECTED, FLOAT_ARGUMENTS,
          FLOAT_ARGUMENTS)
    special = [float_value(bits) for bits in SPECIAL_FLOATS]
    check(program, manifest, {
        'bits_high': lambda f: signed(double_bits(
            struct.unpack('<I', struct.pack('<f', f))[0]) >> 32, 32),
        'bits_low': lambda f: signed(double_bits(
            struct.unpack('<I', struct.pack('<f', f))[0]), 32),
    }, special)
    print('host_variadics=valid')


if __name__ == '__main__':
    main()
