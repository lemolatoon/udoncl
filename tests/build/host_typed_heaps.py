"""Compile Host C with structs and float arrays and run its Udon assembly.

An object whose loads and stores are not all bytes is split into partial
structs (vrc-place-host-objects): the fields of each primitive type of a
record are one part, an array of structures in the Int32 heap (int and
pointer fields), the Single heap (float fields, with no bit conversion), the
Byte heap (char fields) or the UInt16 heap (short fields). This test
compiles an initialized array of `struct { int a; float b; int c; char tag;
}` indexed at run time and at a constant, a second array of the same struct
filled by struct assignment, whole-array memcpy and memset, a float array
summed and searched with pointer loops that compare (`p < end`, `p != end`,
with NULL) and subtract (`p - begin`) its addresses and cleared with a
memset of dynamic size, and a local array of structs. For the UInt16 heap it
compiles initialized arrays of short and unsigned short read back signed
and unsigned, stores of values outside 16 bits, a short array searched with
pointer loops, and a struct of int, short, char, float and unsigned short
fields assigned, copied and cleared. It evaluates the exports with the
interpreter of udon_uasm.py, compares the results with the C semantics and
checks the parts of storage-report.json. A union read as another member than
was stored stays in the raw heap with its reason.
"""

import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess

from udon_uasm import HOST_FLAGS, Program, signed, single, typed_heap_images

HOST = '''\
#include <udoncl/export.h>

UDONCL_PROGRAM("host_typed_heaps");

struct S {
  int a;
  float b;
  int c;
  char tag;
};

static struct S s[8] = {{1, 1.5f, 2, 'x'}, {3, -2.25f, 4, 'y'}};
static struct S copy[8];
static float w[16] = {0.5f, 1.0f, 2.0f};

UDONCL_EXPORT int put(int i, int a, int c, int tag) {
  struct S *p = &s[i & 7];
  p->a = a;
  p->b = (float)a * 0.5f;
  p->c = c;
  p->tag = (char)tag;
  return 0;
}
UDONCL_EXPORT int get_a(int i) { return s[i & 7].a; }
UDONCL_EXPORT float get_b(int i) { return s[i & 7].b; }
UDONCL_EXPORT int get_c(int i) { return s[i & 7].c; }
UDONCL_EXPORT int get_tag(int i) { return s[i & 7].tag; }
UDONCL_EXPORT int get_c2(void) { return s[2].c; }

/* Struct assignment, and whole arrays copied and cleared. */
UDONCL_EXPORT int assign(int to, int from) {
  copy[to & 7] = s[from & 7];
  return 0;
}
UDONCL_EXPORT int copy_all(void) {
  __builtin_memcpy(copy, s, sizeof s);
  return 0;
}
UDONCL_EXPORT int clear_copy(void) {
  __builtin_memset(copy, 0, sizeof copy);
  return 0;
}
UDONCL_EXPORT int copy_a(int i) { return copy[i & 7].a; }
UDONCL_EXPORT float copy_b(int i) { return copy[i & 7].b; }
UDONCL_EXPORT int copy_c(int i) { return copy[i & 7].c; }
UDONCL_EXPORT int copy_tag(int i) { return copy[i & 7].tag; }

/* Walks a struct array with a pointer. */
UDONCL_EXPORT int sum_c(void) {
  int t = 0;
  for (struct S *p = s; p != s + 8; ++p)
    t += p->c;
  return t;
}

/* A float array: indexed, summed and searched with pointers. */
UDONCL_EXPORT float w_get(int i) { return w[i & 15]; }
UDONCL_EXPORT int w_set(int i, float v) {
  w[i & 15] = v;
  return 0;
}
static float sum_range(const float *p, const float *end) {
  float t = 0;
  while (p < end)
    t += *p++;
  return t;
}
UDONCL_EXPORT float w_sum(int from, int to) {
  return sum_range(w + (from & 15), w + (to & 15));
}
static int find_index(const float *begin, const float *end, float v) {
  for (const float *p = begin; p != end; ++p)
    if (*p == v)
      return (int)(p - begin);
  return -1;
}
UDONCL_EXPORT int w_index(float v) { return find_index(w, w + 16, v); }
static const float *find(const float *p, const float *end, float v) {
  for (; p != end; ++p)
    if (*p == v)
      return p;
  return 0;
}
UDONCL_EXPORT int w_contains(int from, float v) {
  return find(w + (from & 15), w + 16, v) != 0;
}
UDONCL_EXPORT int w_clear(int n) {
  __builtin_memset(w, 0, (n & 15) * sizeof(float));
  return 0;
}

/* A local array of structs; every field read is written first. */
UDONCL_EXPORT float local_mix(int a, float b) {
  struct S t[2];
  t[a & 1].a = a;
  t[a & 1].b = b;
  t[(a + 1) & 1].b = 2 * b;
  t[(a + 1) & 1].a = -a;
  return t[0].b + t[1].b + (float)(t[0].a + t[1].a);
}

/* Raw: a float stored and an int loaded over the same bytes. */
union U {
  float f;
  int i;
};
static union U u;
UDONCL_EXPORT int u_set(float f) {
  u.f = f;
  return 0;
}
UDONCL_EXPORT int u_get(void) { return u.i; }

/* A short field and an int field: a UInt16 and an Int32 part. */
struct H {
  short h;
  int x;
};
static struct H hs[2];
UDONCL_EXPORT int h_set(int i, int h, int x) {
  hs[i & 1].h = (short)h;
  hs[i & 1].x = x;
  return hs[(i + 1) & 1].h + hs[i & 1].x;
}

/* Arrays of short and unsigned short, read back signed and unsigned. */
static short sh[8] = {1, -2, 32767, -32768};
static unsigned short uh[8] = {65535, 32768, 7};
UDONCL_EXPORT int sh_get(int i) { return sh[i & 7]; }
UDONCL_EXPORT int sh_get_unsigned(int i) { return (unsigned short)sh[i & 7]; }
UDONCL_EXPORT int uh_get(int i) { return uh[i & 7]; }
UDONCL_EXPORT int sh_set(int i, int v) {
  sh[i & 7] = (short)v;
  return 0;
}
UDONCL_EXPORT int uh_set(int i, int v) {
  uh[i & 7] = (unsigned short)v;
  return 0;
}
static int find_short(const short *begin, const short *end, short v) {
  for (const short *p = begin; p != end; ++p)
    if (*p == v)
      return (int)(p - begin);
  return -1;
}
UDONCL_EXPORT int sh_index(int v) { return find_short(sh, sh + 8, (short)v); }
static const short *find_from(const short *p, const short *end, short v) {
  for (; p < end; ++p)
    if (*p == v)
      return p;
  return 0;
}
UDONCL_EXPORT int sh_contains(int from, int v) {
  return find_from(sh + (from & 7), sh + 8, (short)v) != 0;
}

/* A struct of every heap: Int32 [a], Single [f], Byte [c] and UInt16 [h, u]
   parts of 16-byte records. */
struct M {
  int a;
  short h;
  char c;
  float f;
  unsigned short u;
};
static struct M ms[4] = {{1, -3, 'm', 0.5f, 40000}, {2, 32767, -1, -1.5f, 1}};
static struct M mcopy[4];
UDONCL_EXPORT int m_put(int i, int a, int h, int c, float f) {
  struct M *p = &ms[i & 3];
  p->a = a;
  p->h = (short)h;
  p->c = (char)c;
  p->f = f;
  p->u = (unsigned short)((unsigned)h * 3u);
  return 0;
}
UDONCL_EXPORT int m_a(int i) { return ms[i & 3].a; }
UDONCL_EXPORT int m_h(int i) { return ms[i & 3].h; }
UDONCL_EXPORT int m_c(int i) { return ms[i & 3].c; }
UDONCL_EXPORT float m_f(int i) { return ms[i & 3].f; }
UDONCL_EXPORT int m_u(int i) { return ms[i & 3].u; }
UDONCL_EXPORT int m_assign(int to, int from) {
  mcopy[to & 3] = ms[from & 3];
  return 0;
}
UDONCL_EXPORT int m_copy_all(void) {
  __builtin_memcpy(mcopy, ms, sizeof ms);
  return 0;
}
UDONCL_EXPORT int m_clear(void) {
  __builtin_memset(mcopy, 0, sizeof mcopy);
  return 0;
}
UDONCL_EXPORT int mcopy_a(int i) { return mcopy[i & 3].a; }
UDONCL_EXPORT int mcopy_h(int i) { return mcopy[i & 3].h; }
UDONCL_EXPORT int mcopy_c(int i) { return mcopy[i & 3].c; }
UDONCL_EXPORT float mcopy_f(int i) { return mcopy[i & 3].f; }
UDONCL_EXPORT int mcopy_u(int i) { return mcopy[i & 3].u; }
'''

ARGUMENTS = [0, 1, 2, 7, 8, 15, 16, 100, -1, -9, 2147483647, -2147483648]
VALUES = [0, 1, -1, 3, 127, 128, 255, 300, -129, 65537, 2147483647,
          -2147483648]
FLOATS = [0.0, -0.0, 0.5, 1.0, 2.0, -2.25, 1.5, 3.25, 1e30, -7.0]


def bits(value):
    return struct.unpack('<i', struct.pack('<f', value))[0]


class Model:
    """The C semantics of the exports."""

    def __init__(self):
        record = {'a': 0, 'b': 0.0, 'c': 0, 'tag': 0}
        self.s = [dict(record) for _ in range(8)]
        self.s[0] = {'a': 1, 'b': 1.5, 'c': 2, 'tag': ord('x')}
        self.s[1] = {'a': 3, 'b': -2.25, 'c': 4, 'tag': ord('y')}
        self.copy = [dict(record) for _ in range(8)]
        self.w = [0.5, 1.0, 2.0] + [0.0] * 13
        self.hs = [{'h': 0, 'x': 0} for _ in range(2)]
        self.sh = [1, -2, 32767, -32768] + [0] * 4
        self.uh = [65535, 32768, 7] + [0] * 5
        record = {'a': 0, 'h': 0, 'c': 0, 'f': 0.0, 'u': 0}
        self.ms = [dict(record) for _ in range(4)]
        self.ms[0] = {'a': 1, 'h': -3, 'c': ord('m'), 'f': 0.5, 'u': 40000}
        self.ms[1] = {'a': 2, 'h': 32767, 'c': -1, 'f': -1.5, 'u': 1}
        self.mcopy = [dict(record) for _ in range(4)]

    def put(self, i, a, c, tag):
        self.s[i & 7] = {'a': a, 'b': single(single(float(a)) * 0.5),
                         'c': c, 'tag': signed(tag, 8)}

    def w_sum(self, start, end):
        total = 0.0
        for index in range(start & 15, end & 15):
            total = single(total + self.w[index])
        return total

    def w_index(self, value):
        for index, element in enumerate(self.w):
            if element == value:
                return index
        return -1

    def h_set(self, i, h, x):
        self.hs[i & 1] = {'h': signed(h, 16), 'x': x}
        return signed(self.hs[(i + 1) & 1]['h'] + self.hs[i & 1]['x'], 32)

    def sh_index(self, value):
        for index, element in enumerate(self.sh):
            if element == signed(value, 16):
                return index
        return -1

    def m_put(self, i, a, h, c, f):
        self.ms[i & 3] = {'a': a, 'h': signed(h, 16), 'c': signed(c, 8),
                          'f': f, 'u': (h * 3) & 0xFFFF}


def local_mix(a, b):
    t = [None, None]
    t[a & 1] = (a, b)
    t[(a + 1) & 1] = (signed(-a, 32), single(2 * b))
    total = single(t[0][1] + t[1][1])
    return single(total + single(float(signed(t[0][0] + t[1][0], 32))))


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

    source = output / 'typed_heaps.c'
    source.write_text(HOST, encoding='utf-8')
    module = output / 'typed_heaps.bc'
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

    # The placement: s and copy are one layout of three parts, copy's after
    # s's in each heap; w is one Single part; the local array is an Int32
    # and a Single part of 8-byte records (only a and b are accessed).
    heaps = {heap['heap']: heap for heap in report['typed_heaps']}
    assert sorted(heaps) == ['Byte', 'Int32', 'Single', 'UInt16'], heaps
    assert heaps['Int32']['slot'] == '__vrc_global_bank_i32', heaps
    assert heaps['Single']['slot'] == '__vrc_global_bank_f32', heaps
    assert heaps['UInt16']['slot'] == '__vrc_uint16_heap', heaps
    assert heaps['UInt16']['element_type'] == 'SystemUInt16', heaps
    placed = {entry['name']: entry for entry in report['typed_heap_objects']}
    assert set(placed) == {'s', 'copy', 'w', 'local_mix:alloca0', 'hs', 'sh',
                           'uh', 'ms', 'mcopy'}, placed

    def parts(name):
        return {part['heap']: part for part in placed[name]['parts']}

    for name in ('s', 'copy'):
        assert placed[name]['stride'] == 16, placed[name]
        assert {heap: (part['fields'], part['length'])
                for heap, part in parts(name).items()} == {
            'Int32': ([0, 8], 16), 'Single': ([4], 8), 'Byte': ([12], 8),
        }, placed[name]
    for heap in ('Int32', 'Single', 'Byte'):
        assert parts('copy')[heap]['base'] == \
            parts('s')[heap]['base'] + parts('s')[heap]['length'], placed
    assert placed['copy']['logical_base'] == \
        placed['s']['logical_base'] + 128, placed
    assert parts('s')['Byte']['base'] >= 1, placed
    assert placed['w']['stride'] == 4, placed['w']
    assert {heap: (part['fields'], part['length'])
            for heap, part in parts('w').items()} == {
        'Single': ([0], 16)}, placed['w']
    assert placed['local_mix:alloca0']['stride'] == 8, placed
    assert {heap: part['fields']
            for heap, part in parts('local_mix:alloca0').items()} == {
        'Int32': [0], 'Single': [4]}, placed
    # The UInt16 heap: hs is a UInt16 and an Int32 part of 8-byte records,
    # sh and uh one UInt16 part each, and ms and mcopy one layout of four
    # parts with two UInt16 fields per record, mcopy's after ms's.
    assert placed['hs']['stride'] == 8, placed['hs']
    assert {heap: (part['fields'], part['length'])
            for heap, part in parts('hs').items()} == {
        'Int32': ([4], 2), 'UInt16': ([0], 2)}, placed['hs']
    for name in ('sh', 'uh'):
        assert placed[name]['stride'] == 2, placed[name]
        assert {heap: (part['fields'], part['length'])
                for heap, part in parts(name).items()} == {
            'UInt16': ([0], 8)}, placed[name]
    for name in ('ms', 'mcopy'):
        assert placed[name]['stride'] == 16, placed[name]
        assert {heap: (part['fields'], part['length'])
                for heap, part in parts(name).items()} == {
            'Int32': ([0], 4), 'Single': ([8], 4), 'Byte': ([6], 4),
            'UInt16': ([4, 12], 8),
        }, placed[name]
    for heap in ('Int32', 'Single', 'Byte', 'UInt16'):
        assert parts('mcopy')[heap]['base'] == \
            parts('ms')[heap]['base'] + parts('ms')[heap]['length'], placed
    raw = {entry['name']: entry for entry in report['raw_objects']}
    assert raw['u']['typed_heap_reason'] == 'reinterpreted_access', raw['u']
    assert not any(entry.get('typed_heap_reason') == 'int16_field'
                   for entry in report['raw_objects']), report['raw_objects']

    # The initial images, one per heap of the whole heap, none staged in
    # the raw heap: the Int32 part of s is a0, c0, a1, c1, ..., the Single
    # part b0, b1, ..., the Byte part (after the reserved element 0) tag0,
    # tag1, ...
    assert not any(name.endswith('_heap_image') for name in raw), raw
    sizes = {'Byte': 1, 'UInt16': 2, 'Int32': 4, 'Single': 4}
    images = {}
    for heap, entry in heaps.items():
        images[heap] = (artifact / entry['initializer']).read_bytes()
        assert len(images[heap]) == sizes[heap] * entry['length'], entry

    def image(heap, count, kind):
        return list(struct.unpack(f'<{count}{kind}',
                                  images[heap][:4 * count]))

    assert heaps['Int32']['initialized_length'] >= 16, heaps
    int32 = image('Int32', 16, 'i')
    single_image = image('Single', 8, 'f')
    assert int32[parts('s')['Int32']['base']:][:4] == [1, 2, 3, 4], int32
    assert single_image[parts('s')['Single']['base']:][:2] == [1.5, -2.25], \
        single_image
    byte_base = parts('s')['Byte']['base']
    assert list(images['Byte'][byte_base:byte_base + 2]) == \
        [ord('x'), ord('y')], images['Byte']

    # The UInt16 image holds the 16 bits of each element, 2 bytes per
    # element.
    def staged16(name, count):
        base = 2 * parts(name)['UInt16']['base']
        return list(struct.unpack(f'<{count}H',
                                  images['UInt16'][base:base + 2 * count]))

    assert staged16('sh', 4) == [1, 65534, 32767, 32768], staged16('sh', 4)
    assert staged16('uh', 3) == [65535, 32768, 7], staged16('uh', 3)
    assert staged16('ms', 4) == [65533, 40000, 32767, 1], staged16('ms', 4)

    # The lowering: Get and Set of the typed heaps, Array.Copy and
    # Array.Clear, and no bit conversion of the Single heap's floats.
    lines = [line.strip() for line in assembly.splitlines()]
    for extern in [
        'SystemInt32Array.__Get__SystemInt32__SystemInt32',
        'SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid',
        'SystemSingleArray.__Get__SystemInt32__SystemSingle',
        'SystemSingleArray.__Set__SystemInt32_SystemSingle__SystemVoid',
        'SystemArray.__Copy__SystemArray_SystemInt32_SystemArray_'
        'SystemInt32_SystemInt32__SystemVoid',
        'SystemArray.__Clear__SystemArray_SystemInt32_SystemInt32__'
        'SystemVoid',
        'SystemUInt16Array.__Get__SystemInt32__SystemUInt16',
        'SystemUInt16Array.__Set__SystemInt32_SystemUInt16__SystemVoid',
        'SystemConvert.__ToInt32__SystemUInt16__SystemInt32',
        'SystemConvert.__ToUInt16__SystemInt32__SystemUInt16',
    ]:
        assert f'EXTERN, "{extern}"' in lines, extern
    # The binding sets every typed heap from an image of the whole heap, so
    # the program creates none of them.
    images = {entry['heap']: entry for entry in
              manifest['program']['typed_heap_initializers']}
    assert sorted(images) == sorted(heaps), (images, heaps)
    for heap, entry in images.items():
        assert entry['slot'] == heaps[heap]['slot'], (entry, heaps[heap])
        assert entry['length'] == heaps[heap]['length'], (entry, heaps[heap])
        assert entry['initializer'] == heaps[heap]['initializer'], entry
    for array in ('SystemByteArray', 'SystemUInt16Array', 'SystemSingleArray'):
        assert not any(line.startswith(f'EXTERN, "{array}.__ctor__')
                       for line in lines), array

    exports = Exports(program, manifest)

    def event_code(symbol):
        """The instructions of the event of the export `symbol`, up to the
        next export."""
        label = exports.exports[symbol]['udon_event']
        start = lines.index(f'{label}:')
        end = next((index for index in range(start + 1, len(lines))
                    if lines[index].startswith('.export')), len(lines))
        return lines[start:end]

    for symbol in ('get_b', 'w_get', 'w_set'):
        assert not any('BitConverter' in line for line in event_code(symbol)), \
            symbol

    failures = []

    def expect(call, actual, expected):
        """Floats compare by their bits, so -0.0 is not 0.0."""
        same = (isinstance(actual, float) and bits(actual) == bits(expected)
                if isinstance(expected, float) else actual == expected)
        if not same:
            failures.append(f'{call} = {actual!r}, expected {expected!r}')

    model = Model()

    def check_records(prefix, records):
        for index in range(8):
            for field in ('a', 'b', 'c', 'tag'):
                expect(f'{prefix}_{field}({index})',
                       exports(f'{prefix}_{field}', index),
                       records[index][field])

    check_records('get', model.s)
    expect('get_c2()', exports('get_c2'), model.s[2]['c'])
    expect('sum_c()', exports('sum_c'),
           signed(sum(record['c'] for record in model.s), 32))
    for i in ARGUMENTS:
        for value in VALUES[::3]:
            exports('put', i, value, signed(value * 7, 32), value)
            model.put(i, value, signed(value * 7, 32), value)
            for field in ('a', 'b', 'c', 'tag'):
                expect(f'get_{field}({i})', exports(f'get_{field}', i),
                       model.s[i & 7][field])
    check_records('get', model.s)
    expect('get_c2()', exports('get_c2'), model.s[2]['c'])
    expect('sum_c()', exports('sum_c'),
           signed(sum(record['c'] for record in model.s), 32))

    check_records('copy', model.copy)
    for to, source in ((0, 1), (7, 2), (9, 0), (-1, 15), (3, 3)):
        exports('assign', to, source)
        model.copy[to & 7] = dict(model.s[source & 7])
        check_records('copy', model.copy)
    exports('clear_copy')
    model.copy = [{'a': 0, 'b': 0.0, 'c': 0, 'tag': 0} for _ in range(8)]
    check_records('copy', model.copy)
    exports('copy_all')
    model.copy = [dict(record) for record in model.s]
    check_records('copy', model.copy)

    for i in range(16):
        expect(f'w_get({i})', exports('w_get', i), model.w[i])
    for i, value in zip(ARGUMENTS, FLOATS + FLOATS):
        exports('w_set', i, value)
        model.w[i & 15] = value
    for i in range(16):
        expect(f'w_get({i})', exports('w_get', i), model.w[i])
    for start in ARGUMENTS:
        for end in ARGUMENTS:
            expect(f'w_sum({start}, {end})', exports('w_sum', start, end),
                   model.w_sum(start, end))
    for value in FLOATS + [42.0]:
        expect(f'w_index({value})', exports('w_index', value),
               model.w_index(value))
        for start in ARGUMENTS:
            expect(f'w_contains({start}, {value})',
                   exports('w_contains', start, value),
                   int(value in model.w[start & 15:]))
    for count in (0, 3, 15, 16, -1):
        exports('w_clear', count)
        model.w[:count & 15] = [0.0] * (count & 15)
        for i in range(16):
            expect(f'w_get({i}) after w_clear({count})', exports('w_get', i),
                   model.w[i])
        for i, value in zip(range(16), FLOATS + FLOATS):
            exports('w_set', i, value)
            model.w[i] = value

    for a in ARGUMENTS:
        for b in FLOATS:
            expect(f'local_mix({a}, {b})', exports('local_mix', a, b),
                   local_mix(a, b))
    for value in FLOATS:
        exports('u_set', value)
        expect(f'u_get() after u_set({value})', exports('u_get'),
               bits(value))
    for i in ARGUMENTS:
        for value in VALUES[::4]:
            expect(f'h_set({i}, {value})', exports('h_set', i, value, i),
                   model.h_set(i, value, i))

    def check_shorts():
        for index in range(8):
            expect(f'sh_get({index})', exports('sh_get', index),
                   model.sh[index])
            expect(f'sh_get_unsigned({index})',
                   exports('sh_get_unsigned', index), model.sh[index] & 0xFFFF)
            expect(f'uh_get({index})', exports('uh_get', index),
                   model.uh[index])

    def check_searches():
        for value in [1, -2, 32767, -32768, 65535, 0, 5, 70000, -65536]:
            expect(f'sh_index({value})', exports('sh_index', value),
                   model.sh_index(value))
            for start in ARGUMENTS[::2]:
                expect(f'sh_contains({start}, {value})',
                       exports('sh_contains', start, value),
                       int(signed(value, 16) in model.sh[start & 7:]))

    check_shorts()
    check_searches()
    for i in ARGUMENTS:
        for value in VALUES + [32768, 65535, 65536, 70000, -32769, -65536]:
            exports('sh_set', i, value)
            model.sh[i & 7] = signed(value, 16)
            exports('uh_set', i, value)
            model.uh[i & 7] = value & 0xFFFF
            expect(f'sh_get({i}) after sh_set({value})',
                   exports('sh_get', i), model.sh[i & 7])
            expect(f'uh_get({i}) after uh_set({value})',
                   exports('uh_get', i), model.uh[i & 7])
    check_shorts()
    check_searches()

    def check_m(prefix, records):
        for index in range(4):
            for field in ('a', 'h', 'c', 'f', 'u'):
                expect(f'{prefix}_{field}({index})',
                       exports(f'{prefix}_{field}', index),
                       records[index][field])

    check_m('m', model.ms)
    check_m('mcopy', model.mcopy)
    for i, value, f in zip(ARGUMENTS, VALUES, FLOATS + FLOATS):
        exports('m_put', i, value, value, value, f)
        model.m_put(i, value, value, value, f)
        check_m('m', model.ms)
    for to, source in ((0, 1), (3, 2), (5, 0), (-1, 7), (2, 2)):
        exports('m_assign', to, source)
        model.mcopy[to & 3] = dict(model.ms[source & 3])
        check_m('mcopy', model.mcopy)
    exports('m_clear')
    model.mcopy = [{'a': 0, 'h': 0, 'c': 0, 'f': 0.0, 'u': 0}
                   for _ in range(4)]
    check_m('mcopy', model.mcopy)
    exports('m_copy_all')
    model.mcopy = [dict(record) for record in model.ms]
    check_m('mcopy', model.mcopy)
    assert not failures, '\n'.join(failures[:40])
    print('host_typed_heaps=valid')


if __name__ == '__main__':
    main()
