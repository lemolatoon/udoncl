"""Compile Host C with i8 and i16 arithmetic and run its Udon assembly.

The Udon heap holds an i8 or i16 value in a SystemInt32 whose low bits are
the value, and an i8/i16 add, sub or mul does not wrap. This test compiles
narrow C arithmetic whose result is extended to int, then evaluates the
exported Udon assembly for several arguments with the interpreter of
udon_uasm.py, and compares the results with the C semantics. The shifts and divisions of i8 and i16 values see the
SystemInt32, so they must extend their operands first.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from udon_uasm import (HOST_FLAGS, Program, quotient, signed,
                       typed_heap_images)

# The narrow helpers are not inlined by Clang (-fno-inline), so their
# arithmetic stays i8/i16 and the exports zero- or sign-extend the result.
HOST = '''\
#include <udoncl/export.h>

UDONCL_PROGRAM("host_narrow_integers");

unsigned char add_byte(unsigned char c) { return (unsigned char)(c + 100); }
signed char add_signed_byte(signed char c) { return (signed char)(c + 100); }
signed char triple_signed_byte(signed char c) { return (signed char)(c * 3); }
unsigned short add_half(unsigned short c) {
  return (unsigned short)(c + 40000);
}
short triple_signed_half(short c) { return (short)(c * 3); }
/* ashr i8, ashr i8 of an i8 add, sdiv i8, sdiv i8 of an i8 mul, ashr i16
   and sdiv i16. Clang widens a variable shift amount or divisor and every
   srem to i32. */
signed char halve_signed_byte(signed char c) { return (signed char)(c >> 1); }
signed char halve_signed_byte_sum(signed char c) {
  return (signed char)((signed char)(c + 100) >> 1);
}
signed char divide_signed_byte(signed char c) {
  return (signed char)(c / -3);
}
signed char divide_signed_byte_product(signed char c) {
  return (signed char)((signed char)(c * 3) / 2);
}
short shift_signed_half(short c) { return (short)(c >> 3); }
short divide_signed_half(short c) { return (short)(c / 7); }
/* lshr i8, lshr i8 of an i8 add, udiv i8, udiv i8 of an i8 add, urem i8,
   urem i8 of an i8 mul, lshr i16, udiv i16 and urem i16. Clang widens a
   variable shift amount to i32. */
unsigned char halve_byte(unsigned char c) { return (unsigned char)(c >> 1); }
unsigned char halve_byte_sum(unsigned char c) {
  return (unsigned char)((unsigned char)(c + 100) >> 1);
}
unsigned char divide_byte(unsigned char a, unsigned char b) {
  return (unsigned char)(a / b);
}
unsigned char divide_byte_sum(unsigned char a, unsigned char b) {
  return (unsigned char)((unsigned char)(a + 100) / b);
}
unsigned char remainder_byte(unsigned char c) {
  return (unsigned char)(c % 3);
}
unsigned char remainder_byte_product(unsigned char a, unsigned char b) {
  return (unsigned char)((unsigned char)(a * 3) % b);
}
unsigned short shift_half(unsigned short c) {
  return (unsigned short)(c >> 5);
}
unsigned short divide_half(unsigned short a, unsigned short b) {
  return (unsigned short)(a / b);
}
unsigned short remainder_half(unsigned short a, unsigned short b) {
  return (unsigned short)(a % b);
}
/* llvm.smax.i8 and llvm.smin.i16. */
signed char maximum_signed_byte(signed char a, signed char b) {
  return a > b ? a : b;
}
short minimum_signed_half(short a, short b) { return a < b ? a : b; }

UDONCL_EXPORT int add_byte_word(int c) { return add_byte((unsigned char)c); }
UDONCL_EXPORT int add_signed_byte_word(int c) {
  return add_signed_byte((signed char)c);
}
UDONCL_EXPORT int triple_signed_byte_word(int c) {
  return triple_signed_byte((signed char)c);
}
UDONCL_EXPORT int add_half_word(int c) {
  return add_half((unsigned short)c);
}
UDONCL_EXPORT int triple_signed_half_word(int c) {
  return triple_signed_half((short)c);
}
UDONCL_EXPORT int halve_signed_byte_word(int c) {
  return halve_signed_byte((signed char)c);
}
UDONCL_EXPORT int halve_signed_byte_sum_word(int c) {
  return halve_signed_byte_sum((signed char)c);
}
UDONCL_EXPORT int divide_signed_byte_word(int c) {
  return divide_signed_byte((signed char)c);
}
UDONCL_EXPORT int divide_signed_byte_product_word(int c) {
  return divide_signed_byte_product((signed char)c);
}
UDONCL_EXPORT int shift_signed_half_word(int c) {
  return shift_signed_half((short)c);
}
UDONCL_EXPORT int divide_signed_half_word(int c) {
  return divide_signed_half((short)c);
}
UDONCL_EXPORT int halve_byte_word(int c) {
  return halve_byte((unsigned char)c);
}
UDONCL_EXPORT int halve_byte_sum_word(int c) {
  return halve_byte_sum((unsigned char)c);
}
UDONCL_EXPORT int divide_byte_word(int a, int b) {
  return divide_byte((unsigned char)a, (unsigned char)b);
}
UDONCL_EXPORT int divide_byte_sum_word(int a, int b) {
  return divide_byte_sum((unsigned char)a, (unsigned char)b);
}
UDONCL_EXPORT int remainder_byte_word(int c) {
  return remainder_byte((unsigned char)c);
}
UDONCL_EXPORT int remainder_byte_product_word(int a, int b) {
  return remainder_byte_product((unsigned char)a, (unsigned char)b);
}
UDONCL_EXPORT int shift_half_word(int c) {
  return shift_half((unsigned short)c);
}
UDONCL_EXPORT int divide_half_word(int a, int b) {
  return divide_half((unsigned short)a, (unsigned short)b);
}
UDONCL_EXPORT int remainder_half_word(int a, int b) {
  return remainder_half((unsigned short)a, (unsigned short)b);
}
UDONCL_EXPORT int maximum_signed_byte_word(int a, int b) {
  return maximum_signed_byte((signed char)a, (signed char)b);
}
UDONCL_EXPORT int minimum_signed_half_word(int a, int b) {
  return minimum_signed_half((short)a, (short)b);
}
'''


# The C value of each export.
EXPECTED = {
    'add_byte_word': lambda c: (c + 100) & 0xFF,
    'add_signed_byte_word': lambda c: signed(signed(c, 8) + 100, 8),
    'triple_signed_byte_word': lambda c: signed(signed(c, 8) * 3, 8),
    'add_half_word': lambda c: (c + 40000) & 0xFFFF,
    'triple_signed_half_word': lambda c: signed(signed(c, 16) * 3, 16),
    'halve_signed_byte_word': lambda c: signed(c, 8) >> 1,
    'halve_signed_byte_sum_word': lambda c: signed(signed(c, 8) + 100, 8) >> 1,
    'divide_signed_byte_word': lambda c: quotient(signed(c, 8), -3),
    'divide_signed_byte_product_word':
        lambda c: quotient(signed(signed(c, 8) * 3, 8), 2),
    'shift_signed_half_word': lambda c: signed(c, 16) >> 3,
    'divide_signed_half_word': lambda c: quotient(signed(c, 16), 7),
    'halve_byte_word': lambda c: (c & 0xFF) >> 1,
    'halve_byte_sum_word': lambda c: ((c + 100) & 0xFF) >> 1,
    'divide_byte_word': lambda a, b: (a & 0xFF) // (b & 0xFF),
    'divide_byte_sum_word': lambda a, b: ((a + 100) & 0xFF) // (b & 0xFF),
    'remainder_byte_word': lambda c: (c & 0xFF) % 3,
    'remainder_byte_product_word': lambda a, b: ((a * 3) & 0xFF) % (b & 0xFF),
    'shift_half_word': lambda c: (c & 0xFFFF) >> 5,
    'divide_half_word': lambda a, b: (a & 0xFFFF) // (b & 0xFFFF),
    'remainder_half_word': lambda a, b: (a & 0xFFFF) % (b & 0xFFFF),
    'maximum_signed_byte_word': lambda a, b: max(signed(a, 8), signed(b, 8)),
    'minimum_signed_half_word':
        lambda a, b: min(signed(a, 16), signed(b, 16)),
}

ARGUMENTS = [0, 1, 27, 100, 127, 128, 155, 156, 200, 255, 300, -1, -100,
             25535, 32767, 40000, 65535, -40000]
# The second arguments of the two-argument exports. None is zero in its low
# byte, so each divides.
SECOND_ARGUMENTS = [1, 2, 3, 7, 100, 127, 128, 200, 255, 259, 1000, -1, -3,
                    -100]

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

    source = output / 'narrow.c'
    source.write_text(HOST, encoding='utf-8')
    module = output / 'narrow.bc'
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
    program = Program((artifact / 'host.uasm').read_text(encoding='utf-8'),
                      typed_heaps=typed_heap_images(artifact, manifest))
    exports = {export['c_symbol']: export for export in manifest['exports']}
    assert set(exports) == set(EXPECTED), sorted(exports)
    failures = []
    for symbol, expected in EXPECTED.items():
        export = exports[symbol]
        parameters = export['parameters']
        if len(parameters) == 1:
            calls = [(argument,) for argument in ARGUMENTS]
        else:
            calls = [(argument, second) for argument in ARGUMENTS
                     for second in SECOND_ARGUMENTS]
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
    assert not failures, '\n'.join(failures)
    print('host_narrow_integers=valid')


if __name__ == '__main__':
    main()
