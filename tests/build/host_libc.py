"""Compile Host C that uses C library names and check the Udon assembly."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'infrastructure'))
from unity_artifact import compile_unity_artifact

# The Host flags of udoncl_add_host_library (UdonCLConfig.cmake).
HOST_FLAGS = [
    '-target', 'spir-unknown-unknown', '-x', 'c', '-std=c11', '-nostdlibinc',
    '-Xclang', '-fdefault-calling-conv=cdecl', '-O1', '-fno-inline',
    '-fno-discard-value-names', '-fomit-frame-pointer', '-ffp-contract=off',
    '-emit-llvm', '-c',
]

# Without -ffreestanding Clang gives the definition of a known C library name
# and the calls to it the spir_func calling convention.
STRLEN_HOST = '''\
#include <stddef.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_strlen");

size_t strlen(const char *text) {
  size_t length = 0;
  while (text[length])
    ++length;
  return length;
}

static char buffer[4];

UDONCL_EXPORT int measure(int first) {
  buffer[0] = (char)first;
  buffer[1] = 'b';
  buffer[2] = 0;
  return (int)strlen(buffer);
}
'''

SQRTF_HOST = '''\
#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_sqrtf");

float sqrtf(float);

UDONCL_EXPORT float root(float value) { return sqrtf(value); }
'''

# Clang emits a call to floorf as llvm.floor.f32; an explicit floor_down
# stands for a C library name that stays a call.
HYPOT_HOST = '''\
#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_hypot");

float sqrtf(float);
float floor_down(float);

UDONCL_EXPORT float hypot_floor(float x, float y) {
  return floor_down(sqrtf(x * x + y * y));
}
'''

# Clang emits floorf and fmaxf as llvm.floor.f32 and llvm.maxnum.f32; udonclc
# turns them back into C calls that the link libraries resolve.
FLOORF_HOST = '''\
#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_floorf");

float floorf(float);
float fmaxf(float, float);

UDONCL_EXPORT float floor_at_least(float value, float low) {
  return fmaxf(floorf(value), low);
}
'''

# A C library compiled like UdonLibC: Host flags plus -ffreestanding and
# -fno-builtin. __builtin_floorf still becomes llvm.floor.f32.
LIBRARY_C = '''\
#include <stddef.h>

size_t strlen(const char *text) {
  const char *end = text;
  while (*end)
    ++end;
  return (size_t)(end - text);
}

float floor_scaled(float value, float scale) {
  return __builtin_floorf(value * scale);
}

int unused_library_function(int value) { return value * 3; }

void *memmove(void *destination, const void *source, size_t size) {
  unsigned char *to = destination;
  const unsigned char *from = source;
  if (to < from)
    for (size_t index = 0; index < size; ++index)
      to[index] = from[index];
  else
    while (size--)
      to[size] = from[size];
  return destination;
}
'''

LIBRARY_HOST = '''\
#include <stddef.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_emitted");

size_t strlen(const char *);
float floor_scaled(float, float);

static char text[4];

UDONCL_EXPORT int measure(int first) {
  text[0] = (char)first;
  text[1] = 'x';
  text[2] = 0;
  return (int)strlen(text);
}

UDONCL_EXPORT float scaled(float value) { return floor_scaled(value, 2.0f); }

// Clang emits memmove as llvm.memmove, which udonclc raises natively: the
// library memmove is not called.
void *memmove(void *, const void *, size_t);

UDONCL_EXPORT int shift(int count) {
  text[0] = 'a';
  text[1] = 'b';
  memmove(text + 1, text, (size_t)count);
  return text[count];
}
'''

EXPORTING_LIBRARY_C = '''\
#include <udoncl/export.h>

UDONCL_EXPORT int exported(int value) { return value; }
'''

LIBRARY_FLAGS = ['-ffreestanding', '-fno-builtin']

SQRT_EXTERN = 'EXTERN, "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"'
FLOOR_EXTERN = 'EXTERN, "UnityEngineMathf.__Floor__SystemSingle__SystemSingle"'
MAX_EXTERN = ('EXTERN, '
              '"UnityEngineMathf.__Max__SystemSingle_SystemSingle__SystemSingle"')

LIBM_STUBS = '''\
module {
  llvm.func @sqrtf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @floorf(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Floor__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
  llvm.func @fmaxf(%x: f32, %y: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Max__SystemSingle_SystemSingle__SystemSingle"(%x, %y) : (f32, f32) -> f32
    llvm.return %r : f32
  }
}
'''

LIBM_FLOOR_STUBS = '''\
module {
  llvm.func @floor_down(%x: f32) -> f32 {
    %r = udonhl.extern_call "UnityEngineMathf.__Floor__SystemSingle__SystemSingle"(%x) : (f32) -> f32
    llvm.return %r : f32
  }
}
'''

# udoncl/raw_memory.h hands the raw heap to a bulk extern: a link library
# stub sorts a range of int32 words of it in place.
RAW_SORT_HOST = '''\
#include <stdint.h>
#include <udoncl/array.h>
#include <udoncl/export.h>
#include <udoncl/raw_memory.h>

UDONCL_PROGRAM("host_libc_raw_sort");

void sortInt32Range(udon_int32_array_t array, int32_t index, int32_t length);

static int32_t values[4] = {3, 1, 4, 2};

UDONCL_EXPORT int32_t heap_words(void) {
  return udonInt32ArrayLength(udonRawMemoryArray());
}

UDONCL_EXPORT int32_t sort_values(int32_t count) {
  sortInt32Range(udonRawMemoryArray(), udonRawMemoryWordIndex(values), count);
  return values[0] + values[3];
}
'''

RAW_SORT_STUBS = '''\
module {
  llvm.func @sortInt32Range(%array: !llvm.ptr<201>, %index: i32, %length: i32) {
    udonhl.extern_call "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"(%array, %index, %length) : (!llvm.ptr<201>, i32, i32) -> ()
    llvm.return
  }
}
'''

SORT_EXTERN = ('EXTERN, '
               '"SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__'
               'SystemVoid"')

# A Host MLIR export next to the C Host.
HOST_MLIR = '''\
module attributes {udoncl.program = "host_libc_with_mlir"} {
  func.func @answer() -> i32 attributes {udoncl.export} {
    %value = arith.constant 42 : i32
    return %value : i32
  }
}
'''


class Harness:
    def __init__(self, args):
        self.compiler = Path(args.compiler).resolve()
        self.clang = Path(args.clang).resolve()
        self.include = Path(args.include).resolve()
        self.output = Path(args.output).resolve()

    def host(self, name, source, flags=()):
        path = self.output / f'{name}.c'
        path.write_text(source, encoding='utf-8')
        module = self.output / f'{name}.bc'
        subprocess.run([
            str(self.clang), *HOST_FLAGS, *flags, str(path),
            f'-I{self.include}', '-o', str(module),
        ], check=True)
        return module

    def emit_library(self, output, *arguments):
        return subprocess.run([
            str(self.compiler), '--emit-host-link-library',
            *map(str, arguments), '-o', str(output),
        ], text=True, capture_output=True)

    def llvm_text(self, name, source):
        path = self.output / f'{name}-text.c'
        path.write_text(source, encoding='utf-8')
        text = self.output / f'{name}.ll'
        flags = [flag for flag in HOST_FLAGS if flag != '-c']
        subprocess.run([
            str(self.clang), *flags, '-S', str(path), f'-I{self.include}',
            '-o', str(text),
        ], check=True)
        return text.read_text(encoding='utf-8')

    def compile(self, name, *arguments):
        artifact = self.output / f'{name}-artifact'
        result = compile_unity_artifact(self.compiler, artifact, *arguments)
        return artifact, result

    def uasm(self, name, *arguments):
        artifact, result = self.compile(name, *arguments)
        assert result.returncode == 0, (name, result.stdout, result.stderr)
        return (artifact / 'host.uasm').read_text(encoding='utf-8')

    def rejected(self, name, diagnostic, *arguments):
        _, result = self.compile(name, *arguments)
        assert result.returncode != 0, (name, result.stdout, result.stderr)
        assert diagnostic in result.stderr, (name, diagnostic, result.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', required=True)
    parser.add_argument('--clang', required=True)
    parser.add_argument('--include', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    harness = Harness(args)
    if harness.output.exists():
        shutil.rmtree(harness.output)
    harness.output.mkdir(parents=True)

    # A Host may define and call a C library name itself.
    strlen_host = harness.host('strlen', STRLEN_HOST)
    uasm = harness.uasm('strlen', '--host-llvm', strlen_host)
    assert re.search(r'^\s*\.export __\d+_Measure$', uasm, re.M), uasm

    # A Host that only declares sqrtf links its definition from a Host
    # library given with --host-link-library: an extern stub that calls the
    # Udon extern. Only the library definitions the Host uses are linked.
    sqrtf_host = harness.host('sqrtf', SQRTF_HOST)
    stubs = harness.output / 'libm-stubs.mlir'
    stubs.write_text(LIBM_STUBS, encoding='utf-8')
    uasm = harness.uasm('sqrtf', '--host-llvm', sqrtf_host,
                        '--host-link-library', stubs)
    assert SQRT_EXTERN in uasm, uasm
    assert 'UnityEngineMathf.__Floor__' not in uasm, uasm
    # Without the library the declaration has no definition.
    harness.rejected('sqrtf-unlinked',
                     'Unity library helper requires a definition: sqrtf',
                     '--host-llvm', sqrtf_host)
    # The flag may be repeated; a symbol is resolved from whichever library
    # defines it.
    floor_stubs = harness.output / 'libm-floor.mlir'
    floor_stubs.write_text(LIBM_FLOOR_STUBS, encoding='utf-8')
    hypot_host = harness.host('hypot', HYPOT_HOST)
    uasm = harness.uasm('hypot', '--host-llvm', hypot_host,
                        '--host-link-library', floor_stubs,
                        '--host-link-library', stubs)
    assert SQRT_EXTERN in uasm, uasm
    assert ('EXTERN, "UnityEngineMathf.__Floor__SystemSingle__SystemSingle"'
            in uasm), uasm
    # The f32 math functions Clang emits as LLVM intrinsics resolve from the
    # link libraries like ordinary calls.
    floorf_host = harness.host('floorf', FLOORF_HOST)
    floorf_ir = harness.llvm_text('floorf', FLOORF_HOST)
    assert 'llvm.floor.f32' in floorf_ir, floorf_ir
    assert 'llvm.maxnum.f32' in floorf_ir, floorf_ir
    uasm = harness.uasm('floorf', '--host-llvm', floorf_host,
                        '--host-link-library', stubs)
    assert FLOOR_EXTERN in uasm, uasm
    assert MAX_EXTERN in uasm, uasm
    assert SQRT_EXTERN not in uasm, uasm
    harness.rejected('floorf-unlinked',
                     'Unity library helper requires a definition: f',
                     '--host-llvm', floorf_host)
    # udonclc --emit-host-link-library turns the LLVM IR of a C library
    # into a Host link library: the Host import normalization and the math
    # intrinsic rewrite, then MLIR bytecode (or text for .mlir).
    library_bc = harness.host('library', LIBRARY_C, LIBRARY_FLAGS)
    library_text = harness.output / 'library.mlir'
    result = harness.emit_library(library_text, '--host-llvm', library_bc)
    assert result.returncode == 0, (result.stdout, result.stderr)
    text = library_text.read_text(encoding='utf-8')
    assert re.search(r'llvm\.func [a-z_ ]*@strlen\(', text), text
    assert 'llvm.call @floorf(' in text, text
    assert 'llvm.intr.floor' not in text, text
    assert 'spir_funccc' not in text, text
    library = harness.output / 'library.mlirbc'
    result = harness.emit_library(library, '--host-llvm', library_bc)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert library.read_bytes().startswith(b'ML\xefR'), library
    library_host = harness.host('library-host', LIBRARY_HOST)
    uasm = harness.uasm('library-host', '--host-llvm', library_host,
                        '--host-link-library', library,
                        '--host-link-library', stubs)
    assert re.search(r'^\s*\.export __\d+_Measure$', uasm, re.M), uasm
    assert re.search(r'^\s*\.export __\d+_Shift$', uasm, re.M), uasm
    assert FLOOR_EXTERN in uasm, uasm
    library_host_ir = harness.llvm_text('library-host', LIBRARY_HOST)
    assert 'llvm.memmove' in library_host_ir, library_host_ir
    assert ('SystemBuffer.__BlockCopy__SystemArray_SystemInt32_SystemArray_'
            'SystemInt32_SystemInt32__SystemVoid') in uasm, uasm
    assert SQRT_EXTERN not in uasm, uasm
    # A link library has no program, exports or public buffers.
    exporting = harness.host('exporting', EXPORTING_LIBRARY_C, LIBRARY_FLAGS)
    result = harness.emit_library(harness.output / 'exporting.mlirbc',
                                  '--host-llvm', exporting)
    assert result.returncode != 0, result.stdout
    assert 'Host link library must not' in result.stderr, result.stderr
    result = harness.emit_library(harness.output / 'no-input.mlirbc')
    assert result.returncode != 0, result.stdout
    assert '--emit-host-link-library requires --host-llvm' in result.stderr, (
        result.stderr)
    # A missing library file is an error.
    harness.rejected('missing-library', 'cannot load host library',
                     '--host-llvm', sqrtf_host, '--host-link-library',
                     harness.output / 'missing.mlir')
    # The libraries resolve the C Host also when the Host MLIR is given.
    host_mlir = harness.output / 'with-host-mlir.mlir'
    host_mlir.write_text(HOST_MLIR, encoding='utf-8')
    uasm = harness.uasm('with-host-mlir', '--host-mlir', host_mlir,
                        '--host-llvm', sqrtf_host,
                        '--host-link-library', stubs)
    assert SQRT_EXTERN in uasm, uasm
    assert re.search(r'^\s*\.export Answer$', uasm, re.M), uasm
    # They do not apply to the Host MLIR alone.
    harness.rejected('host-mlir-only',
                     '--host-link-library requires --host-llvm',
                     '--host-mlir', host_mlir, '--host-link-library', stubs)

    # The raw heap is one SystemInt32Array that holds every raw global, one
    # int32 per word. udonRawMemoryArray is that variable itself and
    # udonRawMemoryWordIndex the byte address shifted right by two, so the
    # stub sorts the words of values in place.
    raw_sort_host = harness.host('raw-sort', RAW_SORT_HOST)
    raw_sort_stubs = harness.output / 'raw-sort-stubs.mlir'
    raw_sort_stubs.write_text(RAW_SORT_STUBS, encoding='utf-8')
    artifact, result = harness.compile('raw-sort', '--host-llvm',
                                       raw_sort_host, '--host-link-library',
                                       raw_sort_stubs)
    assert result.returncode == 0, (result.stdout, result.stderr)
    uasm = (artifact / 'host.uasm').read_text(encoding='utf-8')
    lines = [line.strip() for line in uasm.splitlines()]
    assert lines.count(SORT_EXTERN) == 1, uasm
    sort = lines.index(SORT_EXTERN)
    # Every raw access indexes the one raw heap variable.
    heap = re.search(r'^\s*(\S+): %SystemInt32Array, null$', uasm, re.M)
    assert heap and heap.group(1) == '__vrc_raw_heap', uasm
    gets = [index for index, line in enumerate(lines)
            if line == 'EXTERN, "SystemInt32Array.__Get__SystemInt32__'
            'SystemInt32"']
    assert gets and all(lines[index - 3] == 'PUSH, __vrc_raw_heap'
                        for index in gets), uasm
    # The extern gets the raw heap variable, the word index and the count.
    assert lines[sort - 3] == 'PUSH, __vrc_raw_heap', lines[sort - 4:sort + 1]
    word = lines[sort - 2].removeprefix('PUSH, ')
    shift = next(index for index in range(sort, 0, -1)
                 if lines[index] == f'PUSH, {word}' and lines[index + 1] ==
                 'EXTERN, "SystemInt32.__op_RightShift__SystemInt32_'
                 'SystemInt32__SystemInt32"')
    two = lines[shift - 1].removeprefix('PUSH, ')
    assert re.search(rf'^\s*{re.escape(two)}: %SystemInt32, 2$', uasm,
                     re.M), uasm
    # The shifted address is the byte address of values in the raw heap.
    report = json.loads((artifact / 'storage-report.json').read_text(
        encoding='utf-8'))
    objects = {entry['name']: entry
               for entry in report['raw_objects']}
    assert objects['values']['base'] % 4 == 0, objects
    address = lines[shift - 2].removeprefix('PUSH, ')
    sources = {address} | {
        lines[index - 1].removeprefix('PUSH, ')
        for index in range(1, len(lines) - 1)
        if lines[index] == f'PUSH, {address}' and lines[index + 1] == 'COPY'}
    assert any(re.search(rf'^\s*{re.escape(source)}: %SystemInt32, '
                         rf'{objects["values"]["base"]}$', uasm, re.M)
               for source in sources), (sources, uasm)
    # The length of the array is the length of the raw heap.
    length = lines.index('EXTERN, "SystemInt32Array.__get_Length__'
                         'SystemInt32"')
    assert lines[length - 2] == 'PUSH, __vrc_raw_heap', uasm


if __name__ == '__main__':
    main()
