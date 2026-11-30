"""Compile Host C whose out-of-line functions take several buffers.

The placement in typed heaps is context-insensitive: a UDONCL_NOINLINE
function called on several buffers reaches all of them through one
parameter, so UdonLibC's strlen (`s - str`) inlined into it relates two
objects, and a buffer passed next to one that stays raw is shared with raw
memory. vrc-specialize-host-object-arguments clones such a function per
combination of the objects its call sites pass, and drops the clones whose
call sites can share one body again. This test calls strlen,
memcpy, strcmp and memset from out-of-line functions on four buffers and on
a fifth whose address the program observes as an integer, evaluates the
exports with the interpreter of udon_uasm.py, compares the results with the
C semantics, and checks storage-report.json: the four buffers in the Byte
heap, the fifth raw, and the clones with their combinations and call sites.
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

UDONCL_PROGRAM("host_object_clones");

static char greeting[16] = "hello";
static char name[16] = "udon";
static char copy[32];
static char scratch[32];
/* Its address is observed as an integer: it stays in the raw heap. */
static char kept[16] = "kept";

/* Each keeps one Udon body per clone. */
static UDONCL_NOINLINE int measure(const char *text) {
  return (int)strlen(text);
}

static UDONCL_NOINLINE void duplicate(char *destination, const char *source,
                                      int count) {
  memcpy(destination, source, (size_t)count);
  destination[count] = 0;
}

static UDONCL_NOINLINE int same(const char *left, const char *right) {
  int order = strcmp(left, right);
  return order < 0 ? -1 : order > 0;
}

static UDONCL_NOINLINE void clear(char *buffer, int count) {
  memset(buffer, 0, (size_t)count);
}

UDONCL_EXPORT int greeting_length(void) { return measure(greeting); }
UDONCL_EXPORT int name_length(void) { return measure(name); }
UDONCL_EXPORT int kept_length(void) { return measure(kept); }
UDONCL_EXPORT int kept_address(void) {
  return (int)(__UINTPTR_TYPE__)kept;
}

UDONCL_EXPORT int set_greeting(int index, int value) {
  greeting[index & 7] = (char)value;
  return index & 7;
}

UDONCL_EXPORT int copy_greeting(int count) {
  duplicate(copy, greeting, count & 15);
  return measure(copy);
}

UDONCL_EXPORT int copy_name(int count) {
  duplicate(scratch, name, count & 15);
  return measure(scratch);
}

UDONCL_EXPORT int copy_into_kept(int count) {
  duplicate(kept, greeting, count & 7);
  return measure(kept);
}

UDONCL_EXPORT int compare_names(void) { return same(greeting, name); }
UDONCL_EXPORT int compare_copies(void) { return same(copy, scratch); }
UDONCL_EXPORT int compare_kept(void) { return same(kept, greeting); }

UDONCL_EXPORT int clear_copy(int count) {
  clear(copy, count & 31);
  return measure(copy);
}

UDONCL_EXPORT int clear_scratch(int count) {
  clear(scratch, count & 31);
  return measure(scratch);
}

UDONCL_EXPORT int copy_byte(int index) { return copy[index & 31]; }
UDONCL_EXPORT int scratch_byte(int index) { return scratch[index & 31]; }
'''

ARGUMENTS = [0, 1, 3, 4, 5, 7, 8, 15, 16, 31, 32, 100, -1, -100,
             2147483647, -2147483648]
VALUES = [0, 65, 104, 122, 127, 128, 200, 255, 256, 300, -1, -128]


def strlen(memory):
    return memory.index(0)


def strcmp(left, right):
    """The sign of C's strcmp of two NUL-terminated byte strings."""
    index = 0
    while left[index] and left[index] == right[index]:
        index += 1
    difference = left[index] - right[index]
    return -1 if difference < 0 else int(difference > 0)


def text(value, size):
    return list(value.encode('ascii')) + [0] * (size - len(value))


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


def check_report(report):
    """The four buffers in the Byte heap, `kept` raw, and the clones."""
    placed = {entry['name']: entry for entry in report['typed_heap_objects']}
    sizes = {'greeting': 16, 'name': 16, 'copy': 32, 'scratch': 32}
    for name, size in sizes.items():
        assert name in placed, (name, placed)
        assert placed[name]['bytes'] == size, placed[name]
        assert [part['heap'] for part in placed[name]['parts']] == \
            ['Byte'], placed[name]
    raw = {entry['name']: entry for entry in report['raw_objects']}
    assert raw['kept']['typed_heap_reason'] == 'pointer_to_integer', raw
    assert not set(sizes) & set(raw), raw

    clones = report['host_function_clones']
    combinations = {}
    for clone in clones['clones']:
        objects = tuple(tuple(argument['objects'])
                        for argument in clone['combination'])
        assert clone['clone'].startswith(clone['function'] + '__'), clone
        assert clone['operations'] > 0, clone
        assert clone['call_sites'], clone
        combinations[clone['function'], objects] = clone
    expected = {
        ('measure', (('greeting',),)), ('measure', (('name',),)),
        ('measure', (('copy',),)), ('measure', (('scratch',),)),
        ('duplicate', (('copy',), ('greeting',))),
        ('duplicate', (('scratch',), ('name',))),
        ('duplicate', (('kept',), ('greeting',))),
        ('same', (('greeting',), ('name',))),
        ('same', (('copy',), ('scratch',))),
        ('same', (('kept',), ('greeting',))),
    }
    assert expected == set(combinations), sorted(combinations)
    # Each clone of measure is called where its buffer is measured.
    sites = {objects[0][0]: clone['call_sites']
             for (function, objects), clone in combinations.items()
             if function == 'measure'}
    assert sites['greeting'] == ['greeting_length:call0'], sites
    assert sites['name'] == ['name_length:call0'], sites
    assert sorted(sites['copy']) == ['clear_copy:call1',
                                     'copy_greeting:call1'], sites
    # kept stays raw with or without a clone: its call sites keep the
    # original measure.
    fallbacks = {(entry['function'], entry['reason']): entry['call_sites']
                 for entry in clones['fallbacks']}
    assert fallbacks.get(('measure', 'no_placement_unlocked')) == [
        'copy_into_kept:call1', 'kept_length:call0'], fallbacks
    # The two placed buffers clear needs share its one body: their clones
    # were dropped again.
    assert fallbacks.get(('clear', 'no_placement_unlocked')) == [
        'clear_copy:call0', 'clear_scratch:call0'], fallbacks
    assert clones['operations_after'] > clones['operations_before'], clones
    assert clones['operations_after'] - clones['operations_before'] <= \
        clones['growth_budget'], clones
    return raw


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

    source = output / 'object_clones.c'
    source.write_text(HOST, encoding='utf-8')
    module = output / 'object_clones.bc'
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
    raw = check_report(report)

    failures = []

    def expect(call, actual, expected):
        if actual != expected:
            failures.append(f'{call} = {actual}, expected {expected}')

    exports = Exports(program, manifest)
    greeting = text('hello', 16)
    name = text('udon', 16)
    copy = [0] * 32
    scratch = [0] * 32
    kept = text('kept', 16)
    expect('greeting_length()', exports('greeting_length'), 5)
    expect('name_length()', exports('name_length'), 4)
    expect('kept_length()', exports('kept_length'), 4)
    expect('kept_address()', exports('kept_address'), raw['kept']['base'])
    expect('compare_names()', exports('compare_names'), strcmp(greeting, name))
    expect('compare_kept()', exports('compare_kept'), strcmp(kept, greeting))
    for count in ARGUMENTS:
        n = count & 15
        copy[:n] = greeting[:n]
        copy[n] = 0
        expect(f'copy_greeting({count})', exports('copy_greeting', count),
               strlen(copy))
        n = count & 15
        scratch[:n] = name[:n]
        scratch[n] = 0
        expect(f'copy_name({count})', exports('copy_name', count),
               strlen(scratch))
        expect('compare_copies()', exports('compare_copies'),
               strcmp(copy, scratch))
        n = count & 7
        kept[:n] = greeting[:n]
        kept[n] = 0
        expect(f'copy_into_kept({count})', exports('copy_into_kept', count),
               strlen(kept))
        expect('compare_kept()', exports('compare_kept'),
               strcmp(kept, greeting))
        for value in VALUES:
            expect(f'set_greeting({count}, {value})',
                   exports('set_greeting', count, value), count & 7)
            greeting[count & 7] = value & 0xFF
            expect('greeting_length()', exports('greeting_length'),
                   strlen(greeting))
            expect('compare_names()', exports('compare_names'),
                   strcmp(greeting, name))
        n = count & 15
        copy[:n] = greeting[:n]
        copy[n] = 0
        expect(f'copy_greeting({count})', exports('copy_greeting', count),
               strlen(copy))
        for index in range(32):
            expect(f'copy_byte({index})', exports('copy_byte', index),
                   signed(copy[index], 8))
        n = count & 31
        copy[:n] = [0] * n
        expect(f'clear_copy({count})', exports('clear_copy', count),
               strlen(copy))
        n = (count >> 1) & 31
        scratch[:n] = [0] * n
        expect(f'clear_scratch({count >> 1})',
               exports('clear_scratch', count >> 1), strlen(scratch))
        for index in range(32):
            expect(f'scratch_byte({index})', exports('scratch_byte', index),
                   signed(scratch[index], 8))
    assert not failures, '\n'.join(failures[:40])
    print('host_object_clones=valid')


if __name__ == '__main__':
    main()
