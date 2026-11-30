"""Compile Host C that sorts and searches with UdonLibC and run it in Udon.

The Hosts link the UdonLibC link libraries like udoncl_add_unity_library
does for UdonLibC::libc, and their Udon assembly runs with the interpreter
of udon_uasm.py. Every export sorts or searches the words of `data`, which
the test fills and reads back one word per call, and the result is compared
with Python's sort of the same elements under the same order. Every
comparator orders the whole element, so the sorted bytes are unique.

- The `constant` Host calls qsort, the BSD qsort_r (the one <stdlib.h>
  declares with _DEFAULT_SOURCE or _BSD_SOURCE, assembler name
  __bsd_qsort_r) and bsearch with
  constant comparators of 1-, 2-, 3-, 4-, 8- and 12-byte elements, whose
  three-way comparisons Clang folds into llvm.scmp and llvm.ucmp of i8, i16,
  i32 and i64. Each call has its own copy of the library function
  (<function>__<comparator>) and no dispatcher is left.
- The `dynamic` Host picks the comparator of qsort and bsearch from a table
  at run time: one qsort and one bsearch body call it through the
  dispatcher of its signature.
- The `gnu` Host calls the GNU qsort_r of _GNU_SOURCE.

The Udon cost of sorting 64 ints with a constant and with a run-time
comparator is printed; the constant one executes fewer instructions.
"""

import argparse
import json
from pathlib import Path
import random
import shutil
import struct
import subprocess

from udon_uasm import HOST_FLAGS, Program, signed, typed_heap_images

# The data and its accessors, common to every Host.
PRELUDE = '''\
#include <stdint.h>
#include <stdlib.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_sort");

/* The elements, which set_word writes and word reads one word at a time. */
static int data[256];

UDONCL_EXPORT int set_word(int index, int value) {
  data[index] = value;
  return 0;
}

UDONCL_EXPORT int word(int index) { return data[index]; }
'''

CONSTANT = '#define _DEFAULT_SOURCE\n' + PRELUDE + '''
static int compare_ints(const void *a, const void *b) {
  int x = *(const int *)a, y = *(const int *)b;
  return (x > y) - (x < y);
}

static int compare_unsigned_descending(const void *a, const void *b) {
  unsigned x = *(const unsigned *)a, y = *(const unsigned *)b;
  return (y > x) - (y < x);
}

static int compare_chars(const void *a, const void *b) {
  signed char x = *(const signed char *)a, y = *(const signed char *)b;
  return (x > y) - (x < y);
}

static int compare_shorts(const void *a, const void *b) {
  unsigned short x = *(const unsigned short *)a;
  unsigned short y = *(const unsigned short *)b;
  return (x > y) - (x < y);
}

static int compare_longs(const void *a, const void *b) {
  long long x = *(const long long *)a, y = *(const long long *)b;
  return (x > y) - (x < y);
}

/* Three bytes as unsigned bytes, the first most significant. */
static int compare_triples(const void *a, const void *b) {
  const unsigned char *x = a, *y = b;
  for (int i = 0; i < 3; ++i)
    if (x[i] != y[i])
      return x[i] < y[i] ? -1 : 1;
  return 0;
}

struct record {
  int key;
  int first;
  int second;
};

static int compare_records(const void *a, const void *b) {
  const struct record *x = a, *y = b;
  if (x->key != y->key)
    return (x->key > y->key) - (x->key < y->key);
  if (x->first != y->first)
    return (x->first > y->first) - (x->first < y->first);
  return (x->second > y->second) - (x->second < y->second);
}

/* The BSD qsort_r order; the thunk points to the direction, 1 or -1. */
static int compare_directed(void *thunk, const void *a, const void *b) {
  return *(const int *)thunk * compare_ints(a, b);
}

UDONCL_EXPORT int sort_ints(int n) {
  qsort(data, (size_t)n, sizeof(int), compare_ints);
  return 0;
}

UDONCL_EXPORT int sort_unsigned_descending(int n) {
  qsort(data, (size_t)n, sizeof(int), compare_unsigned_descending);
  return 0;
}

UDONCL_EXPORT int sort_chars(int n) {
  qsort(data, (size_t)n, 1, compare_chars);
  return 0;
}

UDONCL_EXPORT int sort_shorts(int n) {
  qsort(data, (size_t)n, sizeof(short), compare_shorts);
  return 0;
}

UDONCL_EXPORT int sort_longs(int n) {
  qsort(data, (size_t)n, sizeof(long long), compare_longs);
  return 0;
}

/* Unaligned, so the elements are swapped as bytes. */
UDONCL_EXPORT int sort_triples(int n) {
  qsort((char *)data + 1, (size_t)n, 3, compare_triples);
  return 0;
}

UDONCL_EXPORT int sort_records(int n) {
  qsort(data, (size_t)n, sizeof(struct record), compare_records);
  return 0;
}

UDONCL_EXPORT int sort_directed(int n, int direction) {
  qsort_r(data, (size_t)n, sizeof(int), &direction, compare_directed);
  return 0;
}

/* The index of `key` in the n sorted ints, or -1. */
UDONCL_EXPORT int search(int key, int n) {
  const int *found =
      bsearch(&key, data, (size_t)n, sizeof(int), compare_ints);
  return found ? (int)(found - data) : -1;
}
'''

DYNAMIC = PRELUDE + '''
static int ascending(const void *a, const void *b) {
  int x = *(const int *)a, y = *(const int *)b;
  return (x > y) - (x < y);
}

static int descending(const void *a, const void *b) {
  return ascending(b, a);
}

/* The low byte first, then the value. */
static int by_low_byte(const void *a, const void *b) {
  int x = *(const int *)a, y = *(const int *)b;
  int order = (x & 255) - (y & 255);
  return order ? order : ascending(a, b);
}

static int (*const comparators[])(const void *, const void *) = {
    ascending, descending, by_low_byte};

UDONCL_EXPORT int sort_choice(int n, int which) {
  qsort(data, (size_t)n, sizeof(int), comparators[which]);
  return 0;
}

UDONCL_EXPORT int search_choice(int which, int key, int n) {
  const int *found =
      bsearch(&key, data, (size_t)n, sizeof(int), comparators[which]);
  return found ? (int)(found - data) : -1;
}
'''

GNU = '#define _GNU_SOURCE\n' + PRELUDE + '''
static int compare_scaled(const void *a, const void *b, void *thunk) {
  int scale = *(const int *)thunk;
  int x = *(const int *)a * scale, y = *(const int *)b * scale;
  return (x > y) - (x < y);
}

UDONCL_EXPORT int sort_scaled(int n, int scale) {
  qsort_r(data, (size_t)n, sizeof(int), compare_scaled, &scale);
  return 0;
}
'''


class CountingCode(list):
    """The instructions of a program, counting the instructions it runs
    (Program.run reads one per step)."""

    count = 0

    def __getitem__(self, index):
        self.count += 1
        return super().__getitem__(index)


class Runner:
    """Runs the exports of one program on one heap, so that data keeps its
    words from one call to the next."""

    def __init__(self, program, manifest):
        self.program = program
        self.heap = program.initial_heap()
        self.exports = {export['c_symbol']: export
                        for export in manifest['exports']}

    def call(self, symbol, *arguments):
        export = self.exports[symbol]
        for parameter, argument in zip(export['parameters'], arguments):
            self.heap[parameter['heap_slot']] = argument
        self.program.run(export['udon_event'], self.heap, limit=10 ** 8)
        return self.heap[export['result']['heap_slot']]

    def store(self, data):
        """Writes `data` (bytes, padded to words) to the start of data."""
        data = data + b'\0' * (-len(data) % 4)
        for index in range(len(data) // 4):
            self.call('set_word', index,
                      struct.unpack_from('<i', data, 4 * index)[0])

    def load(self, count):
        """The first `count` bytes of data."""
        words = [self.call('word', index) for index in range((count + 3) // 4)]
        return b''.join(struct.pack('<i', word) for word in words)[:count]

    def cost(self, symbol, *arguments):
        """The instructions and externs that one call executes."""
        code = CountingCode(self.program.code)
        self.program.code = code
        externs = []
        extern = self.program.extern
        self.program.extern = lambda *items: (externs.append(1),
                                              extern(*items))
        try:
            self.call(symbol, *arguments)
        finally:
            self.program.code = list(code)
            del self.program.extern
        return code.count, len(externs)


def compile_program(args, output, name, text):
    """Compiles Host C linked with the UdonLibC link libraries and returns
    its Udon assembly program, its manifest and its artifact directory."""
    source = output / f'{name}.c'
    source.write_text(text, encoding='utf-8')
    module = output / f'{name}.bc'
    subprocess.run([
        str(args.clang), *HOST_FLAGS,
        *(f'-D{definition}' for definition in args.definition),
        *(f'-I{include}' for include in args.udonlibc_include),
        f'-I{args.include}', str(source), '-o', str(module),
    ], check=True)
    artifact = output / name
    result = subprocess.run([
        str(args.compiler), '--emit-unity-library-bundle', '--host-llvm',
        str(module),
        *(item for library in args.link_library
          for item in ('--host-link-library', str(library))),
        '-o', str(artifact),
    ], text=True, capture_output=True)
    assert result.returncode == 0, (name, result.stdout, result.stderr)
    manifest = json.loads((artifact / 'manifest.json').read_text(
        encoding='utf-8'))
    assembly = (artifact / 'host.uasm').read_text(encoding='utf-8')
    initializer = manifest['program'].get('raw_heap_initializer')
    program = Program(
        assembly, manifest['program'].get('raw_heap_slot'),
        (artifact / initializer).read_bytes() if initializer else b'',
        typed_heap_images(artifact, manifest))
    return program, manifest, artifact


def elements(data, size):
    return [data[i:i + size] for i in range(0, len(data), size)]


def int32(element):
    return struct.unpack('<i', element)[0]


# Each sort of the constant Host: (export, element size, offset into data,
# the key that orders an element).
CONSTANT_SORTS = [
    ('sort_ints', 4, 0, int32),
    ('sort_unsigned_descending', 4, 0,
     lambda e: -struct.unpack('<I', e)[0]),
    ('sort_chars', 1, 0, lambda e: struct.unpack('<b', e)[0]),
    ('sort_shorts', 2, 0, lambda e: struct.unpack('<H', e)[0]),
    ('sort_longs', 8, 0, lambda e: struct.unpack('<q', e)[0]),
    ('sort_triples', 3, 1, bytes),
    ('sort_records', 12, 0, lambda e: struct.unpack('<iii', e)),
]
COUNTS = [0, 1, 2, 6, 7, 8, 40, 41, 64, 75]


def random_bytes(generator, count, few):
    """`count` random bytes; with `few`, every byte is 0, 1 or 255, so most
    elements repeat."""
    if few:
        return bytes(generator.choice((0, 1, 255)) for _ in range(count))
    return bytes(generator.randrange(256) for _ in range(count))


def check_sort(runner, failures, label, symbol, size, offset, key, data,
               *extra):
    runner.store(b'\xa5' * offset + data)
    runner.call(symbol, len(data) // size, *extra)
    actual = runner.load(offset + len(data))
    expected = b'\xa5' * offset + b''.join(sorted(elements(data, size),
                                                   key=key))
    if actual != expected:
        failures.append(f'{label}: {actual.hex()} expected {expected.hex()}')


def check_constant(runner, failures, generator):
    for symbol, size, offset, key in CONSTANT_SORTS:
        for count in COUNTS:
            if offset + count * size > 1024:
                continue
            for pattern in ('random', 'few', 'sorted', 'reversed'):
                data = random_bytes(generator, count * size,
                                    pattern == 'few')
                if pattern in ('sorted', 'reversed'):
                    data = b''.join(sorted(elements(data, size), key=key,
                                           reverse=pattern == 'reversed'))
                check_sort(runner, failures, f'{symbol} {pattern} {count}',
                           symbol, size, offset, key, data)
    for direction in (1, -1):
        data = random_bytes(generator, 4 * 64, False)
        check_sort(runner, failures, f'sort_directed {direction}',
                   'sort_directed', 4, 0,
                   lambda e: direction * int32(e), data, direction)
    values = sorted(generator.sample(range(-1000, 1000), 50))
    runner.store(b''.join(struct.pack('<i', value) for value in values))
    for key in range(-1005, 1005, 7):
        index = runner.call('search', key, len(values))
        expected = values.index(key) if key in values else -1
        if index != expected:
            failures.append(f'search {key}: {index}, expected {expected}')
    if runner.call('search', values[0], 0) != -1:
        failures.append('search of no elements found one')


def check_dynamic(runner, failures, generator):
    keys = [int32, lambda e: -int32(e), lambda e: (e[0], int32(e))]
    for which, key in enumerate(keys):
        for count in (0, 1, 7, 41, 64):
            data = random_bytes(generator, 4 * count, which == 2)
            check_sort(runner, failures, f'sort_choice {which} {count}',
                       'sort_choice', 4, 0, key, data, which)
    for which, key in enumerate(keys):
        values = generator.sample(range(-3000, 3000), 40)
        data = b''.join(sorted((struct.pack('<i', v) for v in values),
                               key=key))
        runner.store(data)
        ordered = [int32(e) for e in elements(data, 4)]
        for value in ordered[::3] + [3001, -3001]:
            index = runner.call('search_choice', which, value, len(ordered))
            expected = ordered.index(value) if value in ordered else -1
            if index != expected:
                failures.append(f'search_choice {which} {value}: {index}, '
                                f'expected {expected}')


def check_gnu(runner, failures, generator):
    for scale in (1, -1):
        data = random_bytes(generator, 4 * 64, False)
        # The products wrap like the C int products.
        check_sort(runner, failures, f'sort_scaled {scale}', 'sort_scaled',
                   4, 0, lambda e: signed(int32(e) * scale, 32), data, scale)


def functions(artifact):
    runtime = (artifact / 'host.async-runtime.mlir').read_text(
        encoding='utf-8')
    recovered = (artifact / 'frontend.recovered.mlir').read_text(
        encoding='utf-8')
    return runtime, recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', required=True, type=Path)
    parser.add_argument('--clang', required=True, type=Path)
    parser.add_argument('--include', required=True, type=Path,
                        help='the UdonCL include directory')
    parser.add_argument('--udonlibc-include', action='append', default=[],
                        type=Path)
    parser.add_argument('--definition', action='append', default=[])
    parser.add_argument('--link-library', action='append', default=[],
                        type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    generator = random.Random(20261129)
    failures = []

    program, manifest, artifact = compile_program(args, output, 'constant',
                                                  CONSTANT)
    runtime, recovered = functions(artifact)
    # One copy of the library function for each constant comparator, whose
    # comparisons are direct: no dispatcher is left.
    for clone in ['qsort__compare_ints', 'qsort__compare_chars',
                  'qsort__compare_shorts', 'qsort__compare_longs',
                  'qsort__compare_triples', 'qsort__compare_records',
                  'qsort__compare_unsigned_descending',
                  '__bsd_qsort_r__compare_directed',
                  'bsearch__compare_ints']:
        if f'func.func private @{clone}(' not in runtime:
            failures.append(f'the constant Host has no {clone}')
    for name in ['qsort', '__bsd_qsort_r', 'bsearch']:
        if f'@{name}(' in runtime:
            failures.append(f'the constant Host keeps the generic {name}')
    if 'vrc.indirect_call_dispatch' in recovered:
        failures.append('the constant Host dispatches a comparator')
    constant = Runner(program, manifest)
    check_constant(constant, failures, generator)

    program, manifest, artifact = compile_program(args, output, 'dynamic',
                                                  DYNAMIC)
    runtime, recovered = functions(artifact)
    for name in ['qsort', 'bsearch']:
        if f'func.func private @{name}(' not in runtime:
            failures.append(f'the dynamic Host has no {name} body')
    if 'vrc.indirect_call_dispatch' not in recovered:
        failures.append('the dynamic Host does not dispatch its comparator')
    dynamic = Runner(program, manifest)
    check_dynamic(dynamic, failures, generator)

    program, manifest, _ = compile_program(args, output, 'gnu', GNU)
    check_gnu(Runner(program, manifest), failures, generator)

    # The cost of sorting the same 64 ints with each kind of comparator.
    data = random_bytes(generator, 4 * 64, False)
    costs = {}
    for name, runner, call in [('constant', constant, ('sort_ints', 64)),
                               ('dynamic', dynamic, ('sort_choice', 64, 0))]:
        runner.store(data)
        costs[name] = runner.cost(*call)
        lines = len((output / name / 'host.uasm').read_text(
            encoding='utf-8').splitlines())
        print(f'qsort64_{name} instructions={costs[name][0]} '
              f'externs={costs[name][1]} host_uasm_lines={lines}')
    if costs['constant'][0] >= costs['dynamic'][0]:
        failures.append(f'the constant comparator costs {costs["constant"]}, '
                        f'the run-time one {costs["dynamic"]}')
    assert not failures, '\n'.join(failures[:40])
    print('udonlibc_sort=passed')


if __name__ == '__main__':
    main()
