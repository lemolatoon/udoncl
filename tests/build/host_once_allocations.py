"""Compile Host C that allocates once and run its Udon assembly.

A malloc or calloc call of a constant size that runs at most once in the
whole program becomes a static object of its size, which the typed-heap
placement then places like any other object (vrc-replace-once-host-
allocations, docs/architecture/host-typed-heaps.md, stage 6). This test
compiles, with UdonLibC's nano-malloc and the arena of UdonLibC::heap:

- an array of 256 structs of an int, a float, a short and a char, allocated
  by calloc behind a null guard that is never reset (`if (!cells) cells =
  calloc(...)`), and freed once, which is a no-op for a static object;
- a table of 1024 ints that the static constructor allocates with malloc
  and fills, so that the build evaluates it and the table is an initialized
  object of the Int32 heap;
- a small float array behind a null guard, which LLVM's GlobalOpt already
  turns into a static `.body` global (vrc-normalize-host-global-address-
  spaces moves it to address space 0);
- a malloc of a size known only at run time and a malloc of a constant size
  in an export that frees and allocates again on every call, which both stay
  in nano-malloc.

It evaluates the exports with the interpreter of udon_uasm.py, compares the
results with the C semantics, and checks the static objects, their typed
heap parts and the host_allocations of storage-report.json.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from udon_uasm import HOST_FLAGS, Program, signed, typed_heap_images

ROOT = Path(__file__).resolve().parents[2]

HOST = '''\
#include <stdlib.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_once_allocations");

/* 12 bytes, 256 of them: 3072 bytes, more than GlobalOpt makes static. */
struct cell {
  int count;
  float weight;
  short level;
  unsigned char tag;
};

static struct cell *cells;

UDONCL_EXPORT int cell_add(int index, int value) {
  if (!cells)
    cells = calloc(256, sizeof *cells);
  struct cell *cell = &cells[index & 255];
  cell->count += value;
  cell->weight += (float)value;
  cell->level = (short)(cell->level - value);
  cell->tag = (unsigned char)(cell->tag + 1);
  return cell->count;
}

UDONCL_EXPORT int cell_count(int index) {
  if (!cells)
    return -1;
  return cells[index & 255].count;
}

/* Whether the weight is `value`: the interpreter has no float to int
   conversion. */
UDONCL_EXPORT int cell_weight_is(int index, int value) {
  if (!cells)
    return -1;
  return cells[index & 255].weight == (float)value;
}

UDONCL_EXPORT int cell_level(int index) {
  if (!cells)
    return -1;
  return cells[index & 255].level;
}

UDONCL_EXPORT int cell_tag(int index) {
  if (!cells)
    return -1;
  return cells[index & 255].tag;
}

/* The cells are never used again after this call. */
UDONCL_EXPORT int cells_release(int unused) {
  (void)unused;
  free(cells);
  return 0;
}

/* 4096 bytes that the static constructor fills: evaluated at build time. */
static int *squares;

static __attribute__((constructor)) void init(void) {
  squares = malloc(1024 * sizeof *squares);
  for (int k = 0; k < 1024; ++k)
    squares[k] = k * k;
}

UDONCL_EXPORT int square(int index) { return squares[index & 1023]; }

/* 64 bytes: LLVM's GlobalOpt makes this allocation static itself. */
static float *weights;

UDONCL_EXPORT int weight_set(int index, int quarters) {
  if (!weights)
    weights = calloc(16, sizeof *weights);
  weights[index & 15] = (float)quarters * 0.25f;
  return index & 15;
}

UDONCL_EXPORT int weight_is(int index, int quarters) {
  if (!weights)
    return -1;
  return weights[index & 15] == (float)quarters * 0.25f;
}

/* A size known only at run time: nano-malloc. */
UDONCL_EXPORT int scratch_sum(int count) {
  int n = (count & 63) + 1;
  int *block = malloc((size_t)n * sizeof *block);
  if (!block)
    return -1;
  for (int i = 0; i < n; ++i)
    block[i] = i * 3 + count;
  int sum = 0;
  for (int i = 0; i < n; ++i)
    sum += block[i];
  free(block);
  return sum;
}

/* A constant size, allocated again on every call: nano-malloc. */
static int *last;

UDONCL_EXPORT int remember(int value) {
  free(last);
  last = malloc(2 * sizeof *last);
  if (!last)
    return -1;
  last[0] = value;
  last[1] = value * 2;
  return last[0] + last[1];
}

UDONCL_EXPORT int recall(int unused) {
  (void)unused;
  return last ? last[1] : -1;
}
''' + (ROOT / 'libraries/udonlibc/host/heap.c').read_text(encoding='utf-8')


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
        self.program.run(export['udon_event'], self.heap, limit=1000000)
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

    source = output / 'once_allocations.c'
    source.write_text(HOST, encoding='utf-8')
    module = output / 'once_allocations.bc'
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

    # Every malloc and calloc call that reaches the Host, with its static
    # object or the reason it keeps nano-malloc. The calloc of weights is
    # gone: GlobalOpt made it static before.
    allocations = {entry['site']: entry for entry in report['host_allocations']}
    assert set(allocations) == {'cell_add:calloc0', 'init:malloc0',
                                'scratch_sum:malloc0', 'remember:malloc0'}, \
        allocations
    assert allocations['cell_add:calloc0'] == {
        'site': 'cell_add:calloc0', 'function': 'cell_add', 'kind': 'calloc',
        'bytes': 3072, 'object': 'cell_add.calloc0', 'once': 'null_guard',
    }, allocations
    assert allocations['init:malloc0'] == {
        'site': 'init:malloc0', 'function': 'init', 'kind': 'malloc',
        'bytes': 4096, 'object': 'init.malloc0', 'once': 'static_constructor',
    }, allocations
    assert allocations['scratch_sum:malloc0']['reason'] == \
        'malloc_dynamic_size', allocations
    assert allocations['remember:malloc0']['reason'] == 'malloc_not_once', \
        allocations
    assert allocations['remember:malloc0']['bytes'] == 8, allocations

    # The static objects are placed: the cells split over four heaps, the
    # squares an initialized Int32 part, the weights a Single part. The
    # arena of nano-malloc stays in the raw heap.
    placed = {entry['name']: entry for entry in report['typed_heap_objects']}
    cells = placed['cell_add.calloc0']
    assert cells['bytes'] == 3072 and cells['stride'] == 12, cells
    assert [(part['heap'], part['fields'], part['length'])
            for part in cells['parts']] == [
        ('Int32', [0], 256), ('Single', [4], 256), ('Byte', [10], 256),
        ('UInt16', [8], 256)], cells
    squares = placed['init.malloc0']
    assert squares['bytes'] == 4096, squares
    assert [(part['heap'], part['length']) for part in squares['parts']] == \
        [('Int32', 1024)], squares
    weights = placed['weights.body']
    assert [(part['heap'], part['length']) for part in weights['parts']] == \
        [('Single', 16)], weights
    heaps = {heap['heap']: heap for heap in report['typed_heaps']}
    assert heaps['Int32']['initialized_length'] >= \
        squares['parts'][0]['base'] + 1024, heaps
    raw = {entry['name']: entry for entry in report['raw_objects']}
    assert 'arena' in raw, raw
    assert not set(placed) & set(raw), (placed, raw)

    failures = []

    def expect(call, actual, expected):
        if actual != expected:
            failures.append(f'{call} = {actual}, expected {expected}')

    exports = Exports(program, manifest)
    for index in (0, 1, 255, 256, -1):
        expect(f'cell_count({index}) before', exports('cell_count', index),
               -1)
    count = [0] * 256
    weight = [0] * 256
    level = [0] * 256
    tag = [0] * 256
    for step, (index, value) in enumerate(
            [(0, 5), (1, -3), (255, 100), (256, 7), (-1, 9), (3, 40000),
             (3, -80000), (17, 1), (0, 2), (300, 12)] * 3):
        slot = index & 255
        count[slot] = signed(count[slot] + value, 32)
        weight[slot] += value
        level[slot] = signed(level[slot] - value, 16)
        tag[slot] = (tag[slot] + 1) & 0xFF
        expect(f'cell_add({index}, {value}) #{step}',
               exports('cell_add', index, value), count[slot])
    for slot in range(256):
        expect(f'cell_count({slot})', exports('cell_count', slot),
               count[slot])
        for value in (weight[slot], weight[slot] + 1):
            expect(f'cell_weight_is({slot}, {value})',
                   exports('cell_weight_is', slot, value),
                   int(value == weight[slot]))
        expect(f'cell_level({slot})', exports('cell_level', slot),
               level[slot])
        expect(f'cell_tag({slot})', exports('cell_tag', slot), tag[slot])
    for index in (0, 1, 2, 31, 32, 1023, 1024, 2047, -1):
        expect(f'square({index})', exports('square', index),
               (index & 1023) ** 2)
    for index in (0, 5, 15, 16):
        expect(f'weight_is({index}, 0) before',
               exports('weight_is', index, 0), -1)
    quarters = [0] * 16
    for index, value in [(0, 3), (5, -7), (15, 100), (16, 9), (21, 1)]:
        expect(f'weight_set({index}, {value})',
               exports('weight_set', index, value), index & 15)
        quarters[index & 15] = value
    for index in range(16):
        for value in (quarters[index], quarters[index] + 1):
            expect(f'weight_is({index}, {value})',
                   exports('weight_is', index, value),
                   int(value == quarters[index]))
    # The free of the static cells is a no-op; nano-malloc's blocks are
    # unaffected by it.
    expect('cells_release', exports('cells_release', 0), 0)
    expect('recall before', exports('recall', 0), -1)
    for round_ in range(3):
        for value in (1, -5, 1000, 2 ** 20):
            expect(f'remember({value}) #{round_}',
                   exports('remember', value), signed(value * 3, 32))
            expect(f'recall #{round_}', exports('recall', 0),
                   signed(value * 2, 32))
        for count_ in (0, 1, 7, 63, 64, 100, -1):
            n = (count_ & 63) + 1
            expect(f'scratch_sum({count_}) #{round_}',
                   exports('scratch_sum', count_),
                   signed(sum(i * 3 + count_ for i in range(n)), 32))
    assert not failures, '\n'.join(failures[:40])
    print('host_once_allocations=valid')


if __name__ == '__main__':
    main()
