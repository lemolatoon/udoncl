"""Compile Host C with function pointers and run its Udon assembly.

A Host C function pointer is the id of an address-taken function (0 is
NULL), and an indirect call is a direct call of a dispatcher that switches
on the id (vrc-lower-host-function-pointers). This test compiles C that
takes function addresses, stores them in globals (a constant table, a
structure initializer), in a structure through a pointer and in locals,
passes them to helpers, selects between them, compares them with each other
and with NULL, and calls them, through the real pipeline. It evaluates every
export with the interpreter of udon_uasm.py for pairs of arguments and
compares the results with the same C compiled natively by the pinned Clang.

Streams like Picolibc's FILE keep put, get and flush pointers of which get
and flush have one signature; their struct-path TBAA fields keep a flush
from reaching get, which calls flush, so the program is not recursive.

A UDONCL_NOINLINE sort called with a constant comparator is cloned for each
comparator (vrc-specialize-host-function-pointer-arguments): its compare is
a direct, inlined call, so the Host has no function id left to dispatch on,
while a comparator chosen at run time keeps the one dispatched body.
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from udon_uasm import HOST_FLAGS, Program, typed_heap_images

HOST = '''\
#include <udoncl/export.h>

UDONCL_PROGRAM("host_function_pointers");

typedef int (*unary)(int);
typedef int (*binary)(int, int);

/* Unsigned arithmetic wraps without signed overflow. */
static int twice(int x) { return (int)((unsigned)x * 2u); }
static int thrice(int x) { return (int)((unsigned)x * 3u); }
static int negate(int x) { return (int)(0u - (unsigned)x); }
static int square(int x) { return (int)((unsigned)x * (unsigned)x); }
static int add(int a, int b) { return (int)((unsigned)a + (unsigned)b); }
static int mix(int a, int b) { return (int)((unsigned)a * 31u ^ (unsigned)b); }

/* A constant table of function pointers. */
static unary const table[4] = {twice, thrice, negate, square};
/* A table of another signature. */
static binary const operators[2] = {add, mix};

/* A structure with function pointer fields, initialized and filled in. */
struct ops {
  unary first;
  binary combine;
  unary last;
  int bias;
};
static struct ops defaults = {thrice, mix, 0, 7};

static void fill(struct ops *ops, int which) {
  ops->first = which & 1 ? twice : negate;
  ops->combine = which & 2 ? add : mix;
  ops->last = which & 4 ? square : 0;
  ops->bias = which;
}

static int run_ops(const struct ops *ops, int x) {
  int value = ops->combine(ops->first(x), ops->bias);
  return ops->last ? ops->last(value) : value;
}

/* A callback applied n times. */
static int apply_n(unary f, int n, int x) {
  for (int i = 0; i < n; ++i)
    x = f(x);
  return x;
}

static unary hook;

UDONCL_EXPORT int table_call(int i, int x) { return table[i & 3](x); }
UDONCL_EXPORT int operator_call(int i, int x) {
  return operators[i & 1](x, i);
}
UDONCL_EXPORT int callback(int a, int b) {
  return apply_n(a & 1 ? twice : negate, b & 3, a);
}
UDONCL_EXPORT int callbacks(int a, int b) {
  return (int)((unsigned)apply_n(table[a & 3], 2, b) +
               (unsigned)apply_n(square, 1, a));
}
UDONCL_EXPORT int default_ops(int a, int b) {
  return (int)((unsigned)run_ops(&defaults, a) + (unsigned)b);
}
UDONCL_EXPORT int filled_ops(int a, int b) {
  struct ops ops;
  fill(&ops, a);
  return run_ops(&ops, b);
}
/* Through the global, which is restored by a structure copy. */
UDONCL_EXPORT int global_ops(int a, int b) {
  struct ops saved = defaults;
  fill(&defaults, b);
  int result = run_ops(&defaults, a);
  defaults = saved;
  return result;
}
UDONCL_EXPORT int null_hook(int a, int b) {
  hook = 0;
  if (a & 1)
    hook = table[(a >> 1) & 3];
  return hook ? hook(b) : -1;
}
UDONCL_EXPORT int compare(int a, int b) {
  unary f = table[a & 3];
  unary g = table[b & 3];
  return (f == g) * 4 + (f == thrice) * 2 + (g != 0);
}
'''

# A UDONCL_NOINLINE sort: one body for each comparator constant.
SORT = '''\
#include <udoncl/export.h>

UDONCL_PROGRAM("host_function_pointers_sort");

typedef int (*compare_fn)(const int *, const int *);

UDONCL_NOINLINE void sort_ints(int *base, int n, compare_fn compare) {
  for (int i = 1; i < n; ++i) {
    int value = base[i];
    int j = i - 1;
    while (j >= 0 && compare(&base[j], &value) > 0) {
      base[j + 1] = base[j];
      --j;
    }
    base[j + 1] = value;
  }
}

static int ascending(const int *a, const int *b) { return *a > *b; }
static int descending(const int *a, const int *b) { return *b > *a; }

static int digest(const int *values) {
  unsigned total = 0;
  for (int i = 0; i < 5; ++i)
    total = total * 131u + (unsigned)values[i];
  return (int)total;
}

UDONCL_EXPORT int sorted_up(int a, int b) {
  int values[5] = {a, b, a ^ b, (int)((unsigned)a - (unsigned)b), b >> 3};
  sort_ints(values, 5, ascending);
  return digest(values);
}
UDONCL_EXPORT int sorted_down(int a, int b) {
  int values[5] = {b, a, a & b, (int)((unsigned)b - (unsigned)a), a >> 2};
  sort_ints(values, 5, descending);
  return digest(values);
}
'''

# The same sort with a comparator chosen at run time: the one body
# dispatches on the comparator's id.
SORT_DYNAMIC = SORT.replace(
    'host_function_pointers_sort', 'host_function_pointers_sort_dynamic'
) + '''
UDONCL_EXPORT int sorted_either(int a, int b) {
  int values[5] = {a, b, a | b, (int)((unsigned)a + (unsigned)b), b >> 1};
  sort_ints(values, 5, a & 1 ? ascending : descending);
  return digest(values);
}
'''

# Streams like Picolibc's FILE: put, get and flush pointers, where get and
# flush have one signature and get calls the flush of another stream. Their
# struct-path TBAA fields keep the flush call from reaching get, which would
# be a recursion; a put that is only ever null is never called.
STREAMS = '''#include <udoncl/export.h>

UDONCL_PROGRAM("host_function_pointers_streams");

struct file;
typedef int (*put_fn)(char, struct file *);
typedef int (*get_fn)(struct file *);
struct file {
  unsigned short unget;
  unsigned char flags;
  put_fn put;
  get_fn get;
  get_fn flush;
  int value;
};

static int flush_out(struct file *f) {
  f->value = (int)((unsigned)f->value + 100u);
  return 0;
}
static int flush(struct file *f) { return f->flush ? f->flush(f) : 0; }
static struct file out_stream;
static int get_in(struct file *f) {
  flush(&out_stream);
  return f->value++;
}
static int put_out(char c, struct file *f) {
  f->value = (int)((unsigned)f->value * 3u + (unsigned)c);
  return c;
}
static struct file in_stream = {0, 1, 0, get_in, 0, 5};
static struct file out_stream = {0, 2, put_out, 0, flush_out, 0};

static int get(struct file *f) { return f->get(f); }
static int put(int c, struct file *f) { return f->put((char)c, f); }
static struct file *pick(int which) {
  return which ? &in_stream : &out_stream;
}

UDONCL_EXPORT int stream(int a, int b) {
  in_stream.value = 5;
  out_stream.value = 0;
  put(a, &out_stream);
  int got = get(&in_stream);
  flush(pick(b & 1));
  return (int)((unsigned)out_stream.value + (unsigned)got * 7u +
               (unsigned)in_stream.value);
}

struct sink {
  int (*put)(char, struct sink *);
  int count;
};
static struct sink unset;

UDONCL_EXPORT int guarded(int a, int b) {
  unset.count = b;
  return unset.put ? unset.put((char)a, &unset) : unset.count;
}
'''

ARGUMENTS = [0, 1, -1, 2, 7, 100, -100, 65535, 2147483647, -2147483648]


def run(command, **kwargs):
    return subprocess.run([str(item) for item in command], check=True,
                          **kwargs)


def exports(source):
    return re.findall(r'UDONCL_EXPORT int (\w+)\(int \w+, int \w+\)', source)


def native_results(args, output, name, source):
    """The result of every export for each pair of ARGUMENTS, from the
    source compiled natively."""
    runtime = ['-fms-runtime-lib=dll'] if sys.platform == 'win32' else []
    extension = '.exe' if sys.platform == 'win32' else ''
    host = output / f'{name}-native.c'
    host.write_text(source, encoding='utf-8')
    symbols = exports(source)
    driver = output / f'{name}-driver.c'
    arguments = ', '.join(f'(int){value}' if value >= 0 else
                          f'(int)({value}LL)' for value in ARGUMENTS)
    driver.write_text(
        '#include <stdio.h>\n' +
        ''.join(f'int {symbol}(int, int);\n' for symbol in symbols) +
        f'static const int arguments[] = {{{arguments}}};\n'
        'int main(void) {\n'
        '  for (unsigned i = 0; i < sizeof arguments / sizeof *arguments; '
        '++i)\n'
        '    for (unsigned j = 0; j < sizeof arguments / sizeof *arguments; '
        '++j) {\n' +
        ''.join(f'      printf("{symbol} %d %d %d\\n", arguments[i], '
                f'arguments[j], {symbol}(arguments[i], arguments[j]));\n'
                for symbol in symbols) +
        '    }\n'
        '  return 0;\n'
        '}\n', encoding='utf-8')
    executable = output / f'{name}-native{extension}'
    run([args.clang, *runtime, '-std=c11', '-O1', '-ffp-contract=off',
         '-nostdlibinc', '-ffreestanding', f'-I{Path(args.include).resolve()}',
         '-c', host, '-o', output / f'{name}-native.o'])
    run([args.clang, *runtime, '-std=c11', '-c', driver, '-o',
         output / f'{name}-driver.o'])
    run([args.clang, *runtime, output / f'{name}-native.o',
         output / f'{name}-driver.o', '-o', executable])
    printed = run([executable], text=True, capture_output=True).stdout
    results = {}
    for line in printed.splitlines():
        symbol, a, b, value = line.split()
        results[symbol, int(a), int(b)] = int(value)
    return results


def compile_program(args, output, name, source):
    """Compiles the Host C `source` and returns its Udon program, manifest
    and artifact directory."""
    host = output / f'{name}.c'
    host.write_text(source, encoding='utf-8')
    module = output / f'{name}.bc'
    run([Path(args.clang).resolve(), *HOST_FLAGS, host,
         f'-I{Path(args.include).resolve()}', '-o', module])
    artifact = output / name
    result = subprocess.run([
        str(Path(args.compiler).resolve()), '--emit-unity-library-bundle',
        '--host-llvm', str(module), '-o', str(artifact),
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


def check(program, manifest, expected, symbols):
    """Runs every export for each pair of ARGUMENTS and compares the result
    with the native one."""
    exported = {export['c_symbol']: export for export in manifest['exports']}
    assert set(symbols) == set(exported), sorted(exported)
    failures = []
    for symbol in symbols:
        export = exported[symbol]
        for a in ARGUMENTS:
            for b in ARGUMENTS:
                heap = program.initial_heap()
                for parameter, argument in zip(export['parameters'], (a, b)):
                    heap[parameter['heap_slot']] = argument
                program.run(export['udon_event'], heap)
                actual = heap[export['result']['heap_slot']]
                if actual != expected[symbol, a, b]:
                    failures.append(f'{symbol}({a}, {b}) = {actual}, '
                                    f'expected {expected[symbol, a, b]}')
    assert not failures, '\n'.join(failures[:40])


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

    for name, source in [('host', HOST), ('streams', STREAMS),
                         ('sort', SORT), ('sort_dynamic', SORT_DYNAMIC)]:
        program, manifest, artifact = compile_program(args, output, name,
                                                      source)
        check(program, manifest, native_results(args, output, name, source),
              exports(source))
        runtime_ir = (artifact / 'host.async-runtime.mlir').read_text(
            encoding='utf-8')
        if name == 'sort':
            # One body for each comparator, whose compare is direct: no
            # function id is left to dispatch on.
            for clone in ('sort_ints__ascending', 'sort_ints__descending'):
                assert f'func.func private @{clone}(' in runtime_ir, clone
            assert '@sort_ints(' not in runtime_ir, 'sort_ints was kept'
            assert 'udonhl.ptrtoint' not in runtime_ir, (
                'a specialized sort dispatches its comparator')
        elif name == 'sort_dynamic':
            assert 'func.func private @sort_ints(' in runtime_ir
            assert 'udonhl.ptrtoint' in runtime_ir, (
                'the run-time comparator is not dispatched')
    print('host_function_pointers=valid')


if __name__ == '__main__':
    main()
