"""Compile Host C with byte buffers and run its Udon assembly.

An object whose every access is an i8 load or store moves out of the raw
heap into the Byte heap, one SystemByteArray (vrc-place-host-objects). This
test compiles a byte table, a byte buffer and a local byte buffer that are
indexed at run time; a byte buffer walked with pointers, which compares
them (`p < end`, `p != end`, with NULL) and subtracts them (`p - begin`)
within the buffer; a char buffer measured by UdonLibC's strlen; and a byte
buffer whose address the program observes as an integer. It evaluates the
exports with the interpreter of udon_uasm.py and compares the results with
the C semantics. All but the last are in the Byte heap of
storage-report.json, whose element 0 is reserved (no object is at the null
address), with the table's bytes in the initial image after it; the last
stays in the raw heap with its reason, and the address it returns is its
raw-heap address.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from udon_uasm import HOST_FLAGS, Program, signed, typed_heap_images

HOST = '''\
#include <string.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_byte_heap");

static const unsigned char digits[16] = {3, 1, 4, 1, 5, 9, 2, 6,
                                         5, 3, 5, 8, 9, 7, 9, 3};
static unsigned char buffer[32];
static unsigned char kept[8];

UDONCL_EXPORT int digit(int index) { return digits[index & 15]; }

UDONCL_EXPORT int put(int index, int value) {
  buffer[index & 31] = (unsigned char)value;
  return index & 31;
}

UDONCL_EXPORT int get(int index) { return buffer[index & 31]; }

UDONCL_EXPORT int get_signed(int index) {
  return (signed char)buffer[index & 31];
}

/* Every byte of the local buffer is written before it is read. */
UDONCL_EXPORT int rotate(int start, int seed) {
  unsigned char local[8];
  for (int i = 0; i < 8; ++i)
    local[(start + i) & 7] = (unsigned char)(seed + i);
  return local[seed & 7] * 1000 + local[(start + 5) & 7];
}

/* The address is observed as an integer: kept stays in the raw heap. */
UDONCL_EXPORT int kept_address(int index, int value) {
  kept[index & 7] = (unsigned char)value;
  return (int)(__UINTPTR_TYPE__)&kept[index & 7];
}

UDONCL_EXPORT int kept_byte(int index) { return kept[index & 7]; }

/* Pointers compared and subtracted within one buffer, and with NULL. Every
   start is known only at run time, so the loops keep their pointers. */
static unsigned char walked[16];

/* Writes seed, seed + 1, ... while the cursor is below the end, then sums
   the bytes until the cursor is the end. */
static int fill_until(unsigned char *begin, unsigned char *end, int seed) {
  for (unsigned char *p = begin; p < end; ++p)
    *p = (unsigned char)seed++;
  int sum = 0;
  for (unsigned char *p = begin; p != end; ++p)
    sum += *p;
  return sum;
}

UDONCL_EXPORT int walk_fill(int start, int seed) {
  return fill_until(walked + (start & 15), walked + 16, seed);
}

/* How far from the start the first byte equal to stop, or the end, is. */
static int span(const unsigned char *begin, const unsigned char *end,
                int stop) {
  const unsigned char *p = begin;
  while (p < end && *p != (unsigned char)stop)
    ++p;
  return (int)(p - begin);
}

UDONCL_EXPORT int walk_span(int start, int stop) {
  return span(walked + (start & 15), walked + 16, stop);
}

/* The first byte equal to value, or NULL. */
static const unsigned char *find(const unsigned char *p,
                                 const unsigned char *end, int value) {
  for (; p != end; ++p)
    if (*p == (unsigned char)value)
      return p;
  return 0;
}

UDONCL_EXPORT int walk_contains(int start, int value) {
  return find(walked + (start & 15), walked + 16, value) != 0;
}

UDONCL_EXPORT int walk_get(int index) { return walked[index & 15]; }

/* UdonLibC's strlen, which returns the distance s - str, on a static char
   buffer. */
static char text[24];

UDONCL_EXPORT int text_length(int count) {
  int length = count < 0 ? 0 : count > 23 ? 23 : count;
  for (int i = 0; i < length; ++i)
    text[i] = (char)('a' + i);
  text[length] = 0;
  return (int)strlen(text);
}
'''

ARGUMENTS = [0, 1, 7, 15, 16, 31, 32, 100, 255, 256, 300, -1, -100,
             2147483647, -2147483648]
VALUES = [0, 1, 127, 128, 255, 256, 300, -1, -128, -129, 65535,
          2147483647, -2147483648]
DIGITS = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3]


def fill_until(walked, start, seed):
    """walk_fill on the bytes of walked: the sum of the bytes it wrote."""
    for index in range(start & 15, 16):
        walked[index] = (seed + index - (start & 15)) & 0xFF
    return sum(walked[start & 15:])


def span(walked, start, stop):
    begin = start & 15
    for index in range(begin, 16):
        if walked[index] == (stop & 0xFF):
            return index - begin
    return 16 - begin


def rotate(start, seed):
    local = [0] * 8
    for i in range(8):
        local[(start + i) & 7] = (seed + i) & 0xFF
    return signed(local[seed & 7] * 1000 + local[(start + 5) & 7], 32)


class Exports:
    """Calls the exports of one program instance, whose heap persists from
    call to call as it does on the VM."""

    def __init__(self, program, manifest):
        self.program = program
        self.heap = program.initial_heap()
        self.exports = {export['c_symbol']: export
                        for export in manifest['exports']}

    def __call__(self, symbol, *arguments):
        export = self.exports[symbol]
        for parameter, argument in zip(export['parameters'], arguments):
            self.heap[parameter['heap_slot']] = argument
        self.program.run(export['udon_event'], self.heap)
        return self.heap[export['result']['heap_slot']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', required=True)
    parser.add_argument('--clang', required=True)
    parser.add_argument('--include', required=True)
    parser.add_argument('--udonlibc-include', action='append', default=[],
                        help='an include directory of UdonLibC')
    parser.add_argument('--definition', action='append', default=[],
                        help='a preprocessor definition of UdonLibC')
    parser.add_argument('--link-library', action='append', default=[],
                        help='a UdonLibC Host link library')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    source = output / 'byte_heap.c'
    source.write_text(HOST, encoding='utf-8')
    module = output / 'byte_heap.bc'
    subprocess.run([
        str(Path(args.clang).resolve()), *HOST_FLAGS,
        *(f'-D{definition}' for definition in args.definition),
        *(f'-I{Path(include).resolve()}' for include in args.udonlibc_include),
        str(source), f'-I{Path(args.include).resolve()}', '-o', str(module),
    ], check=True)
    artifact = output / 'artifact'
    result = subprocess.run([
        str(Path(args.compiler).resolve()), '--emit-unity-library-bundle',
        '--host-llvm', str(module),
        *(item for library in args.link_library
          for item in ('--host-link-library', str(Path(library).resolve()))),
        '-o', str(artifact),
    ], text=True, capture_output=True)
    assert result.returncode == 0, (result.stdout, result.stderr)

    manifest = json.loads((artifact / 'manifest.json').read_text(
        encoding='utf-8'))
    report = json.loads((artifact / 'storage-report.json').read_text(
        encoding='utf-8'))
    assembly = (artifact / 'host.uasm').read_text(encoding='utf-8')
    initializer = manifest['program'].get('raw_heap_initializer')
    raw_heap = (artifact / initializer).read_bytes() if initializer else b''
    program = Program(assembly, manifest['program'].get('raw_heap_slot'),
                      raw_heap, typed_heap_images(artifact, manifest))

    # The placement: the table and the buffers in the Byte heap after the
    # reserved element 0, the table first because only it has an initial
    # image. The walked buffer and the strlen text are placed although their
    # addresses are compared and subtracted: always within one of them, or
    # with NULL.
    heaps = report['typed_heaps']
    assert [heap['heap'] for heap in heaps] == ['Byte'], heaps
    byte_heap = heaps[0]
    placed = {entry['name']: entry for entry in report['typed_heap_objects']}
    sizes = {'digits': 16, 'buffer': 32, 'rotate:alloca0': 8, 'walked': 16,
             'text': 24}
    assert set(placed) == set(sizes), placed
    for name, size in sizes.items():
        parts = placed[name]['parts']
        assert placed[name]['bytes'] == size, placed[name]
        assert [part['heap'] for part in parts] == ['Byte'], parts
        assert parts[0]['length'] == size, parts
        assert parts[0]['base'] >= 1, parts
    assert placed['digits']['parts'][0]['base'] == 1, placed
    assert byte_heap['initialized_length'] == 1 + 16, byte_heap
    assert byte_heap['length'] == 1 + sum(sizes.values()), byte_heap
    raw = {entry['name']: entry for entry in report['raw_objects']}
    assert not set(sizes) & set(raw), raw
    assert raw['kept']['typed_heap_reason'] == 'pointer_to_integer', raw
    # The initial image, the reserved zero byte and then the table, is the
    # start of the Byte heap's own image, byte-heap.bytes, which holds the
    # whole heap. Nothing of it is staged in the raw heap.
    assert '__vrc_byte_heap_image' not in raw, raw
    assert byte_heap['initializer'] == 'byte-heap.bytes', byte_heap
    image = (artifact / byte_heap['initializer']).read_bytes()
    assert len(image) == byte_heap['length'], (len(image), byte_heap)
    assert list(image[:17]) == [0] + DIGITS, image
    assert not any(image[17:]), image
    lines = [line.strip() for line in assembly.splitlines()]
    assert 'EXTERN, "SystemByteArray.__Get__SystemInt32__SystemByte"' \
        in lines, assembly
    assert 'EXTERN, "SystemByteArray.__Set__SystemInt32_SystemByte__' \
        'SystemVoid"' in lines, assembly

    failures = []

    def expect(call, actual, expected):
        if actual != expected:
            failures.append(f'{call} = {actual}, expected {expected}')

    exports = Exports(program, manifest)
    for index in ARGUMENTS:
        expect(f'digit({index})', exports('digit', index),
               DIGITS[index & 15])
    # put masks a value to 8 bits; Convert.ToByte of an unmasked value
    # would halt the interpreter as it halts the VM.
    memory = [0] * 32
    for index in ARGUMENTS:
        for value in VALUES:
            expect(f'put({index}, {value})', exports('put', index, value),
                   index & 31)
            memory[index & 31] = value & 0xFF
            expect(f'get({index})', exports('get', index), memory[index & 31])
            expect(f'get_signed({index})', exports('get_signed', index),
                   signed(memory[index & 31], 8))
    for index in range(32):
        expect(f'get({index})', exports('get', index), memory[index])
    for start in ARGUMENTS:
        for seed in VALUES:
            expect(f'rotate({start}, {seed})',
                   exports('rotate', start, seed), rotate(start, seed))
    for index in ARGUMENTS:
        expect(f'kept_address({index}, 200)',
               exports('kept_address', index, 200),
               raw['kept']['base'] + (index & 7))
        expect(f'kept_byte({index})', exports('kept_byte', index), 200)
    walked = [0] * 16
    for start in ARGUMENTS:
        for seed in VALUES:
            expected = fill_until(walked, start, seed)
            expect(f'walk_fill({start}, {seed})',
                   exports('walk_fill', start, seed), expected)
            for stop in (seed, seed + 3, seed + 20, walked[15], -1):
                expect(f'walk_span({start}, {stop})',
                       exports('walk_span', start, stop),
                       span(walked, start, stop))
                expect(f'walk_contains({start}, {stop})',
                       exports('walk_contains', start, stop),
                       int((stop & 0xFF) in walked[start & 15:]))
    for index in range(16):
        expect(f'walk_get({index})', exports('walk_get', index),
               walked[index])
    for count in (-5, 0, 1, 2, 7, 22, 23, 24, 100):
        expect(f'text_length({count})', exports('text_length', count),
               max(0, min(count, 23)))
    assert not failures, '\n'.join(failures[:40])
    print('host_byte_heap=valid')


if __name__ == '__main__':
    main()
