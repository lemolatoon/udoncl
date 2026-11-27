"""Compile Host C with i8 and i16 arithmetic and run its Udon assembly.

The Udon heap holds an i8 or i16 value in a SystemInt32 whose low bits are
the value, and an i8/i16 add, sub or mul does not wrap. This test compiles
narrow C arithmetic whose result is extended to int, then evaluates the
exported Udon assembly for several arguments with a small interpreter of the
instructions and SystemInt32 externs it uses, and compares the results with
the C semantics. The shifts and divisions of i8 and i16 values see the
SystemInt32, so they must extend their operands first.
"""

import argparse
import json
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
'''


def signed(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def quotient(lhs, rhs):
    """The C (and C#) quotient, rounded toward zero."""
    magnitude = abs(lhs) // abs(rhs)
    return magnitude if (lhs < 0) == (rhs < 0) else -magnitude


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
}

ARGUMENTS = [0, 1, 27, 100, 127, 128, 155, 156, 200, 255, 300, -1, -100,
             25535, 32767, 40000, 65535, -40000]

# Instruction sizes in bytes; a jump to 0xFFFFFFFC returns.
SIZES = {'NOP': 4, 'POP': 4, 'COPY': 4, 'PUSH': 8, 'JUMP_IF_FALSE': 8,
         'JUMP': 8, 'EXTERN': 8, 'JUMP_INDIRECT': 8, 'ANNOTATION': 8}
RETURN = 0xFFFFFFFC

WORD_OPERATORS = {
    'Addition': lambda a, b: a + b,
    'Subtraction': lambda a, b: a - b,
    'Multiplication': lambda a, b: a * b,
    'LogicalAnd': lambda a, b: a & b,
    'LogicalOr': lambda a, b: a | b,
    'LogicalXor': lambda a, b: a ^ b,
    'LeftShift': lambda a, b: a << (b & 31),
    'RightShift': lambda a, b: a >> (b & 31),
    'Division': quotient,
}
WORD_COMPARISONS = {
    'LessThan': lambda a, b: a < b,
    'LessThanOrEqual': lambda a, b: a <= b,
    'GreaterThan': lambda a, b: a > b,
    'GreaterThanOrEqual': lambda a, b: a >= b,
    'Equality': lambda a, b: a == b,
    'Inequality': lambda a, b: a != b,
}


def parse_value(kind, text):
    if text == 'null':
        return False if kind == 'SystemBoolean' else 0
    if kind == 'SystemBoolean':
        return text == 'true'
    return int(text, 0)


class Program:
    """The data and code sections of Udon assembly."""

    def __init__(self, text):
        self.data = {}
        self.code = []
        self.labels = {}
        section = None
        address = 0
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('.export'):
                continue
            if line in ('.data_start', '.code_start'):
                section = line
                continue
            if line in ('.data_end', '.code_end'):
                section = None
                continue
            if section == '.data_start':
                match = re.fullmatch(r'(\S+):\s*%(\S+),\s*(.+)', line)
                assert match, line
                self.data[match[1]] = parse_value(match[2], match[3].strip())
            elif section == '.code_start':
                if line.endswith(':'):
                    self.labels[line[:-1]] = address
                    continue
                opcode, _, operand = line.partition(',')
                opcode = opcode.strip()
                self.code.append((address, opcode, operand.strip()))
                address += SIZES[opcode]
        self.at = {address: index for index, (address, _, _) in
                   enumerate(self.code)}

    def run(self, event, heap):
        index = self.at[self.labels[event]]
        stack = []
        for _ in range(10000):
            _, opcode, operand = self.code[index]
            index += 1
            if opcode == 'PUSH':
                stack.append(operand)
            elif opcode == 'POP':
                stack.pop()
            elif opcode == 'NOP':
                pass
            elif opcode == 'COPY':
                target = stack.pop()
                heap[target] = heap[stack.pop()]
            elif opcode == 'JUMP':
                target = int(operand, 0)
                if target == RETURN:
                    return
                index = self.at[target]
            elif opcode == 'JUMP_IF_FALSE':
                if not heap[stack.pop()]:
                    index = self.at[int(operand, 0)]
            elif opcode == 'EXTERN':
                self.extern(operand.strip('"'), stack, heap)
            else:
                raise AssertionError(f'unsupported instruction {opcode}')
        raise AssertionError(f'{event} did not return')

    @staticmethod
    def extern(signature, stack, heap):
        match = re.fullmatch(
            r'SystemInt32\.__op_(\w+?)__SystemInt32_SystemInt32__(\w+)',
            signature)
        assert match, f'unsupported extern {signature}'
        result = stack.pop()
        rhs = heap[stack.pop()]
        lhs = heap[stack.pop()]
        name = match[1]
        if name in WORD_OPERATORS:
            heap[result] = signed(WORD_OPERATORS[name](lhs, rhs), 32)
        elif name in WORD_COMPARISONS:
            heap[result] = WORD_COMPARISONS[name](lhs, rhs)
        else:
            raise AssertionError(f'unsupported extern {signature}')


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

    program = Program((artifact / 'host.uasm').read_text(encoding='utf-8'))
    manifest = json.loads((artifact / 'manifest.json').read_text(
        encoding='utf-8'))
    exports = {export['c_symbol']: export for export in manifest['exports']}
    assert set(exports) == set(EXPECTED), sorted(exports)
    failures = []
    for symbol, expected in EXPECTED.items():
        export = exports[symbol]
        (parameter,) = export['parameters']
        for argument in ARGUMENTS:
            heap = dict(program.data)
            heap[parameter['heap_slot']] = argument
            program.run(export['udon_event'], heap)
            actual = heap[export['result']['heap_slot']]
            if actual != expected(argument):
                failures.append(
                    f'{symbol}({argument}) = {actual}, '
                    f'expected {expected(argument)}')
    assert not failures, '\n'.join(failures)
    print('host_narrow_integers=valid')


if __name__ == '__main__':
    main()
