"""Compile Host C with memcpy, memmove and memset and run its Udon assembly.

A memcpy or memmove of the raw heap is one Buffer.BlockCopy and a zero
memset of word-aligned raw memory one Array.Clear; other fills store one
byte and double it with BlockCopy. A byte buffer whose memory operations
only reach Byte heap objects, or have one end in the raw heap that is known
at compile time, moves to the Byte heap (vrc-place-host-objects), where a
zero memset is one Array.Clear of bytes. This test compiles copies within
and between buffers (overlapping in both directions, unaligned, of size
zero, of constant and dynamic size) and fills (zero and nonzero, aligned
and unaligned) of raw and Byte heap buffers, evaluates the exports with the
interpreter of udon_uasm.py, compares every byte with the C semantics, and
checks the placements and the reasons of storage-report.json.
"""

import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess

from udon_uasm import HOST_FLAGS, Program, signed, typed_heap_images

HOST = '''\
#include <udoncl/export.h>

UDONCL_PROGRAM("host_bulk_memory");

/* Byte heap: bytes, and memory operations among Byte heap objects or with a
   raw end known at compile time. */
static unsigned char bytes[32];
static unsigned char spare[32];
/* Raw: the address is observed as an integer. */
static unsigned char raw[32] __attribute__((aligned(4)));
/* Raw: words, which a copy of a dynamic size that need not be whole words
   reaches. */
static int words[8];
/* Raw: a memory operation may reach it or the raw buffer. */
static unsigned char either[16];
static unsigned char either_dynamic[16];

UDONCL_EXPORT int raw_address(void) { return (int)(__UINTPTR_TYPE__)raw; }

UDONCL_EXPORT int get_bytes(int i) { return bytes[i & 31]; }
UDONCL_EXPORT int get_spare(int i) { return spare[i & 31]; }
UDONCL_EXPORT int get_raw(int i) { return raw[i & 31]; }
UDONCL_EXPORT int get_word(int i) { return words[i & 7]; }
UDONCL_EXPORT int get_either(int i) { return either[i & 15]; }
UDONCL_EXPORT int get_either_dynamic(int i) { return either_dynamic[i & 15]; }

UDONCL_EXPORT int seed(int salt) {
  for (int i = 0; i < 32; ++i) {
    bytes[i] = (unsigned char)(i * 7 + salt);
    spare[i] = (unsigned char)(i * 5 + salt + 1);
    raw[i] = (unsigned char)(i * 3 + salt + 2);
  }
  for (int i = 0; i < 8; ++i)
    words[i] = i * 0x01010101 + salt;
  return 0;
}

/* Dynamic sizes, overlapping in both directions within one object. */
UDONCL_EXPORT int move_bytes(int to, int from, int n) {
  __builtin_memmove(bytes + (to & 15), bytes + (from & 15), n & 15);
  return 0;
}
UDONCL_EXPORT int move_raw(int to, int from, int n) {
  __builtin_memmove(raw + (to & 15), raw + (from & 15), n & 15);
  return 0;
}
/* Between two objects of the same heap. */
UDONCL_EXPORT int copy_spare(int to, int from, int n) {
  __builtin_memcpy(spare + (to & 15), bytes + (from & 15), n & 15);
  return 0;
}
UDONCL_EXPORT int copy_raw_words(int to, int from, int n) {
  __builtin_memcpy((char *)words + (to & 15), raw + (from & 15), n & 15);
  return 0;
}
/* Between the Byte heap and the raw heap. */
UDONCL_EXPORT int bytes_to_words(int to, int from, int n) {
  __builtin_memcpy((char *)words + (to & 15), bytes + (from & 15), n & 15);
  return 0;
}
UDONCL_EXPORT int words_to_bytes(int to, int from, int n) {
  __builtin_memcpy(bytes + (to & 15), (char *)words + (from & 15), n & 15);
  return 0;
}
/* Constant sizes. */
UDONCL_EXPORT int constant_copies(void) {
  __builtin_memmove(bytes + 1, bytes, 11);
  __builtin_memmove(bytes + 13, bytes + 16, 13);
  __builtin_memcpy(spare + 1, bytes + 2, 13);
  __builtin_memmove(raw + 3, raw + 1, 11);
  __builtin_memcpy(raw + 18, bytes + 3, 13);
  return 0;
}
/* Dynamic fills. */
UDONCL_EXPORT int fill_bytes(int at, int value, int n) {
  __builtin_memset(bytes + (at & 15), value, n & 15);
  return 0;
}
UDONCL_EXPORT int clear_bytes(int at, int n) {
  __builtin_memset(bytes + (at & 15), 0, n & 15);
  return 0;
}
UDONCL_EXPORT int fill_raw(int at, int value, int n) {
  __builtin_memset(raw + (at & 15), value, n & 15);
  return 0;
}
UDONCL_EXPORT int clear_raw(int at, int n) {
  __builtin_memset(raw + (at & 15), 0, n & 15);
  return 0;
}
/* Word aligned at run time: Array.Clear of words. */
UDONCL_EXPORT int clear_words(int at, int n) {
  __builtin_memset(words + (at & 3), 0, (unsigned)(n & 3) * 4);
  return 0;
}
/* Constant fills. */
UDONCL_EXPORT int constant_fills(int value) {
  __builtin_memset(bytes + 3, value, 7);
  __builtin_memset(bytes + 17, 0, 13);
  __builtin_memset(raw + 19, value, 11);
  return 0;
}
/* Words 1..3 of raw: one Array.Clear of literal words. */
UDONCL_EXPORT int clear_raw_words(void) {
  __builtin_memset(raw + 4, 0, 12);
  return 0;
}
/* Known not to be word aligned: the byte fill. */
UDONCL_EXPORT int clear_raw_unaligned(void) {
  __builtin_memset(raw + 1, 0, 6);
  return 0;
}
/* A destination that is either of two objects: one of them is raw. */
UDONCL_EXPORT int touch_either(int first, int value) {
  unsigned char *target = first ? either : raw;
  __builtin_memset(target, value, 9);
  return 0;
}
UDONCL_EXPORT int copy_either(int first, int n) {
  unsigned char *target = first ? either_dynamic : raw;
  __builtin_memcpy(target, bytes, n & 15);
  return 0;
}
'''

ARGUMENTS = [0, 1, 2, 3, 4, 5, 7, 8, 11, 13, 15, 16, 17, 31, -1, -6]
VALUES = [0, 1, 127, 128, 255, 256, 300, -1, -128, -129]


class Memory:
    """The C model of the program's objects."""

    def __init__(self):
        self.bytes = bytearray(32)
        self.spare = bytearray(32)
        self.raw = bytearray(32)
        self.words = bytearray(32)
        self.either = bytearray(16)
        self.either_dynamic = bytearray(16)

    @staticmethod
    def move(target, to, source, start, count):
        target[to:to + count] = bytes(source[start:start + count])

    @staticmethod
    def fill(target, at, value, count):
        target[at:at + count] = bytes([value & 0xFF]) * count

    def seed(self, salt):
        for i in range(32):
            self.bytes[i] = (i * 7 + salt) & 0xFF
            self.spare[i] = (i * 5 + salt + 1) & 0xFF
            self.raw[i] = (i * 3 + salt + 2) & 0xFF
        for i in range(8):
            self.words[4 * i:4 * i + 4] = struct.pack(
                '<i', signed(i * 0x01010101 + salt, 32))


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
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    source = output / 'bulk_memory.c'
    source.write_text(HOST, encoding='utf-8')
    module = output / 'bulk_memory.bc'
    subprocess.run([
        str(Path(args.clang).resolve()), *HOST_FLAGS, str(source),
        f'-I{Path(args.include).resolve()}', '-o', str(module),
    ], check=True)
    artifact = output / 'artifact'
    result = subprocess.run([
        str(Path(args.compiler).resolve()), '--emit-unity-library-bundle',
        '--host-llvm', str(module), '-o', str(artifact),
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

    failures = []

    def expect(call, actual, expected):
        if actual != expected:
            failures.append(f'{call} = {actual}, expected {expected}')

    exports = Exports(program, manifest)
    memory = Memory()

    def compare(after):
        for i in range(32):
            expect(f'{after}: bytes[{i}]', exports('get_bytes', i),
                   memory.bytes[i])
            expect(f'{after}: spare[{i}]', exports('get_spare', i),
                   memory.spare[i])
            expect(f'{after}: raw[{i}]', exports('get_raw', i), memory.raw[i])
        for i in range(8):
            expect(f'{after}: words[{i}]', exports('get_word', i),
                   struct.unpack('<i', memory.words[4 * i:4 * i + 4])[0])
        for i in range(16):
            expect(f'{after}: either[{i}]', exports('get_either', i),
                   memory.either[i])
            expect(f'{after}: either_dynamic[{i}]',
                   exports('get_either_dynamic', i),
                   memory.either_dynamic[i])

    salt = 0

    def reseed():
        nonlocal salt
        salt += 1
        exports('seed', salt)
        memory.seed(salt)

    reseed()
    compare('seed')
    # Copies of every size 0..15 from and to every offset class; to < from
    # and to > from overlap in both directions.
    for to, start, count in [(t, f, n) for t in ARGUMENTS[:8]
                             for f in ARGUMENTS[:8]
                             for n in (0, 1, 3, 4, 5, 8, 13, 15, -1)]:
        reseed()
        n = count & 15
        exports('move_bytes', to, start, count)
        memory.move(memory.bytes, to & 15, memory.bytes, start & 15, n)
        exports('move_raw', to, start, count)
        memory.move(memory.raw, to & 15, memory.raw, start & 15, n)
        exports('copy_spare', to, start, count)
        memory.move(memory.spare, to & 15, memory.bytes, start & 15, n)
        exports('copy_raw_words', to, start, count)
        memory.move(memory.words, to & 15, memory.raw, start & 15, n)
        exports('bytes_to_words', start, to, count)
        memory.move(memory.words, start & 15, memory.bytes, to & 15, n)
        exports('words_to_bytes', to, start, count)
        memory.move(memory.bytes, to & 15, memory.words, start & 15, n)
        compare(f'copies({to}, {start}, {count})')
    reseed()
    exports('constant_copies')
    memory.move(memory.bytes, 1, memory.bytes, 0, 11)
    memory.move(memory.bytes, 13, memory.bytes, 16, 13)
    memory.move(memory.spare, 1, memory.bytes, 2, 13)
    memory.move(memory.raw, 3, memory.raw, 1, 11)
    memory.move(memory.raw, 18, memory.bytes, 3, 13)
    compare('constant_copies()')
    for at in ARGUMENTS:
        for value in VALUES:
            for count in (0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, -1):
                n = count & 15
                exports('fill_bytes', at, value, count)
                memory.fill(memory.bytes, at & 15, value, n)
                exports('fill_raw', at, value, count)
                memory.fill(memory.raw, at & 15, value, n)
            compare(f'fills({at}, {value})')
            reseed()
        for count in (0, 1, 3, 4, 5, 8, 12, 15, -1):
            n = count & 15
            exports('clear_bytes', at, count)
            memory.fill(memory.bytes, at & 15, 0, n)
            exports('clear_raw', at, count)
            memory.fill(memory.raw, at & 15, 0, n)
            exports('clear_words', at, count)
            memory.fill(memory.words, (at & 3) * 4, 0, (count & 3) * 4)
            compare(f'clears({at}, {count})')
            reseed()
    for value in VALUES:
        exports('constant_fills', value)
        memory.fill(memory.bytes, 3, value, 7)
        memory.fill(memory.bytes, 17, 0, 13)
        memory.fill(memory.raw, 19, value, 11)
        compare(f'constant_fills({value})')
        reseed()
    exports('clear_raw_words')
    memory.fill(memory.raw, 4, 0, 12)
    compare('clear_raw_words()')
    exports('clear_raw_unaligned')
    memory.fill(memory.raw, 1, 0, 6)
    compare('clear_raw_unaligned()')
    for first in (1, 0):
        for value in (5, 250):
            exports('touch_either', first, value)
            memory.fill(memory.either if first else memory.raw, 0, value, 9)
            compare(f'touch_either({first}, {value})')
        for count in (0, 7, 15):
            exports('copy_either', first, count)
            memory.move(memory.either_dynamic if first else memory.raw, 0,
                        memory.bytes, 0, count & 15)
            compare(f'copy_either({first}, {count})')
    assert not failures, '\n'.join(failures[:40])

    # The placement: bytes and spare in the Byte heap; every other object
    # raw with its reason.
    placed = {entry['name']: entry for entry in report['typed_heap_objects']}
    assert set(placed) == {'bytes', 'spare'}, placed
    for name in ('bytes', 'spare'):
        parts = placed[name]['parts']
        assert placed[name]['bytes'] == 32, placed[name]
        assert [part['heap'] for part in parts] == ['Byte'], parts
    raw = {entry['name']: entry for entry in report['raw_objects']}
    reasons = {name: raw[name].get('typed_heap_reason')
               for name in ('raw', 'words', 'either', 'either_dynamic')}
    assert reasons == {
        'raw': 'pointer_to_integer',
        'words': 'partial_record_memory_operation',
        'either': 'bulk_memory_operation',
        'either_dynamic': 'variable_size_memory_operation',
    }, reasons
    expect('raw_address()', exports('raw_address'), raw['raw']['base'])
    assert not failures, '\n'.join(failures)
    # The lowering: no byte loops; BlockCopy, Array.Clear of both heaps
    # and Buffer.SetByte.
    lines = [line.strip() for line in assembly.splitlines()]
    for extern in [
        'SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_'
        'SystemInt32_SystemInt32__SystemVoid',
        'SystemArray.__Clear__SystemArray_SystemInt32_SystemInt32__'
        'SystemVoid',
        'SystemBuffer.__SetByte__SystemArray_SystemInt32_SystemByte__'
        'SystemVoid',
        'SystemByteArray.__Set__SystemInt32_SystemByte__SystemVoid',
    ]:
        assert f'EXTERN, "{extern}"' in lines, extern
    for scratch in ('__vrc_raw_memcpy_counter',
                    '__vrc_raw_memset_scratch_counter'):
        assert scratch not in assembly, scratch

    def event_code(symbol):
        """The instructions of the event of the export `symbol`, up to the
        next export."""
        label = exports.exports[symbol]['udon_event']
        start = lines.index(f'{label}:')
        end = next((index for index in range(start + 1, len(lines))
                    if lines[index].startswith('.export')), len(lines))
        return lines[start:end]

    # Known word-aligned words need no run-time alignment test.
    words_code = event_code('clear_raw_words')
    assert any('SystemArray.__Clear__' in line for line in words_code),         words_code
    assert not any('__vrc_memset_aligned' in line for line in words_code),         words_code
    print('host_bulk_memory=valid')


if __name__ == '__main__':
    main()
