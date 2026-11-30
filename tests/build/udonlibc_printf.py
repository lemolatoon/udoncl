"""Compile Host C that formats with the UdonLibC printf family and run it.

The Host links the UdonLibC link libraries like udoncl_add_unity_library
does for UdonLibC::libc, and every format runs through the real pipeline:
Picolibc's vfprintf with its varargs on the va stack, its 64-bit integer
conversions and its float engines. The exported Udon assembly is evaluated
with the interpreter of udon_uasm.py, and the formatted bytes, read back
through an export, are compared with the expected strings, which are those
of the native test (tests/runtime/udonlibc_printf.c).

A Host that formats only into strings defines no stdio hook. A second Host
defines udonlibc_write over two capture buffers and checks printf, fprintf,
vprintf and vfprintf on stdout and stderr, a write that fails part of the
way and stdin, which is not open for writing.

Every program is compiled with --no-host-printf-expansion, so the calls with
a constant format keep the generic path too; udonlibc_printf_expand.py
compares that path with the expansion of constant formats.
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess

from udon_uasm import HOST_FLAGS, Program, signed, typed_heap_images

# Each export formats into `out` with one call of the family. The engine
# (__udonlibc_string_vfprintf) is UDONCL_NOINLINE, so the program holds one
# copy of it for all the calls. The format is picked from a table by the
# first argument.

# (format, int argument, expected)
INT_CASES = [
    ('%d', 0, '0'), ('%d', 42, '42'), ('%i', -42, '-42'),
    ('%d', 2147483647, '2147483647'), ('%d', -2147483648, '-2147483648'),
    ('%u', -1, '4294967295'), ('%x', 255, 'ff'), ('%X', 255, 'FF'),
    ('%x', -559038737, 'deadbeef'), ('%o', 8, '10'), ('%#x', 255, '0xff'),
    ('%#o', 8, '010'), ('%#x', 0, '0'), ('%5d', 42, '   42'),
    ('%-5d|', 42, '42   |'), ('%05d', -42, '-0042'), ('%+d', 42, '+42'),
    ('% d', 42, ' 42'), ('%+05d', 42, '+0042'), ('%#05x', 15, '0x00f'),
    ('%.3d', -7, '-007'), ('%05.3d', 7, '  007'), ('%.0d', 0, ''),
    ('%hd', 65535, '-1'), ('%hhu', 257, '1'), ('%hhx', -1, 'ff'),
    ('%c', 65, 'A'), ('%3c', 65, '  A'), ('%c', 0x1e9, '\xe9'),
    ('%p', 0x1234, '0x1234'), ('%p', 0, '0'), ('[%d%%]', 100, '[100%]'),
    ('%y', 1, '%y'),
]
# (format, long long argument, expected)
LONG_CASES = [
    ('%lld', -9223372036854775808, '-9223372036854775808'),
    ('%lld', 9223372036854775807, '9223372036854775807'),
    ('%llu', -1, '18446744073709551615'),
    ('%llx', 0x123456789abcdef, '123456789abcdef'),
    ('%llo', -1, '1777777777777777777777'),
    ('%ld', -123456789, '-123456789'),
    ('%ld', 4294967296, '4294967296'),
    ('%jd', -5, '-5'),
    ('%20lld|', -1311768467463790320, '-1311768467463790320|'),
    ('%-+22lld|', 1, '+1                    |'),
]
# (format, float bits, expected): a float is passed as the double it is
# promoted to, and formatted with the digits of Picolibc's dtoa engine.
FLOAT_CASES = [
    ('%f', 0x00000000, '0.000000'), ('%f', 0x80000000, '-0.000000'),
    ('%f', 0x3FC00000, '1.500000'), ('%f', 0xC0100000, '-2.250000'),
    ('%f', 0x40490FDB, '3.141593'), ('%f', 0x501502F9, '10000000000.000000'),
    ('%.10f', 0x3DCCCCCD, '0.1000000015'), ('%.2f', 0x3F80A3D7, '1.00'),
    ('%.0f', 0x3FE00000, '2'), ('%.0f', 0x3FC00000, '1'),
    ('%#.0f', 0x3F800000, '1.'), ('%08.2f', 0xBFC00000, '-0001.50'),
    ('%+.2f', 0x3FC00000, '+1.50'), ('%.20f', 0x3F000000,
                                     '0.50000000000000000000'),
    ('%f', 0x7F7FFFFF, '340282346638528860000000000000000000000.000000'),
    ('%e', 0x00000000, '0.000000e+00'), ('%e', 0x47F12000, '1.234560e+05'),
    ('%e', 0x2EDBE6FF, '1.000000e-10'), ('%e', 0x00800000, '1.175494e-38'),
    ('%e', 0x00000001, '1.401298e-45'), ('%e', 0x007FFFFF, '1.175494e-38'),
    ('%e', 0x7F7FFFFF, '3.402823e+38'), ('%E', 0x3FC00000, '1.500000E+00'),
    ('%.3e', 0x4640E800, '1.235e+04'), ('%#.0e', 0x4640E400, '1.e+04'),
    ('%010.1e', 0xBFC00000, '-001.5e+00'),
    ('%g', 0x00000000, '0'), ('%g', 0x80000000, '-0'), ('%g', 0x3FC00000, '1.5'),
    ('%g', 0x47C35000, '100000'), ('%g', 0x49742400, '1e+06'),
    ('%g', 0x38D1B717, '0.0001'), ('%g', 0x3727C5AC, '1e-05'),
    ('%g', 0x4CEB79A3, '1.23457e+08'), ('%G', 0x2EDBE6FF, '1E-10'),
    ('%#g', 0x3FC00000, '1.50000'), ('%.3g', 0x40490FDB, '3.14'),
    ('%g', 0x00000001, '1.4013e-45'), ('%g', 0x3DCCCCCD, '0.1'),
    ('%a', 0x3F800000, '0x1p+0'), ('%a', 0x3FC00000, '0x1.8p+0'),
    ('%a', 0xC0000000, '-0x1p+1'), ('%a', 0x00000000, '0x0p+0'),
    ('%a', 0x3DCCCCCD, '0x1.99999ap-4'), ('%A', 0x3FC00000, '0X1.8P+0'),
    ('%a', 0x00000001, '0x1p-149'), ('%a', 0x7F7FFFFF, '0x1.fffffep+127'),
    ('%.2a', 0x3F800000, '0x1.00p+0'),
    ('%f', 0x7F800000, 'inf'), ('%f', 0xFF800000, '-inf'),
    ('%F', 0x7F800000, 'INF'), ('%e', 0x7FC00000, 'nan'),
    ('%f', 0xFFC00000, '-nan'), ('%E', 0x7FC00000, 'NAN'),
    ('%5f', 0x7F800000, '  inf'), ('%-5f|', 0x7F800000, 'inf  |'),
    ('%+f', 0x7F800000, '+inf'), ('%05f', 0x7F800000, '  inf'),
]
# (format, string argument, expected); the argument is a constant.
STRING_CASES = [
    ('%s', 'hello', 'hello'), ('%.3s', 'hello', 'hel'),
    ('%10s', 'hello', '     hello'), ('%-10s|', 'hello', 'hello     |'),
    ('%5.3s', 'hello', '  hel'), ('%s', '', ''), ('%s', None, '(null)'),
    ('<%s>', 'a b', '<a b>'),
]
# (format, three int arguments, expected): widths and precisions from the
# arguments, and positional arguments.
TRIPLE_CASES = [
    ('%*d', (5, 42, 0), '   42'), ('%*d|', (-5, 42, 0), '42   |'),
    ('%.*d', (3, 7, 0), '007'), ('%.*d', (-1, 7, 0), '7'),
    ('%*.*d', (6, 3, 7), '   007'), ('%d %d %d', (1, -2, 3), '1 -2 3'),
    ('%3$d %1$d %2$d', (1, 2, 3), '3 1 2'), ('%1$d %1$d', (5, 0, 0), '5 5'),
    ('%1$*2$d', (7, 5, 0), '    7'), ('%1$.*2$d|%1$d', (7, 3, 0), '007|7'),
    ('%2$*1$d|%3$c', (4, 9, 120), '   9|x'),
]
# (format, an int, a long long, a float and a char, expected): positional
# arguments that skip slots of every size.
MIXED_CASES = [
    ('%d %lld %.1f %c', '3 12884901888 2.5 x'),
    ('%4$c %3$.1f %2$lld %1$d', 'x 2.5 12884901888 3'),
    ('%3$f %1$d %2$lld %4$c', '2.500000 3 12884901888 x'),
    ('%2$lld %4$c %1$d %3$g', '12884901888 x 3 2.5'),
]


def c_string(text):
    if text is None:
        return '(const char *)0'
    escaped = ''.join(
        ch if ch.isalnum() or ch in ' %$*.#+-|<>[]' else f'\\x{ord(ch):02x}'
        for ch in text)
    return f'"{escaped}"'


def table(name, formats):
    items = ',\n  '.join(c_string(item) for item in formats)
    return f'static const char *const {name}[] = {{\n  {items}\n}};\n'


HOST = '''\
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_printf");

/* The formatted bytes, which out_word reads back. */
static char out[256];

{tables}

UDONCL_EXPORT int format_int(int which, int x) {{
  return snprintf(out, sizeof out, int_formats[which], x);
}}

UDONCL_EXPORT int format_long(int which, int low, int high) {{
  long long x = (long long)(((unsigned long long)(unsigned)high << 32) |
                            (unsigned)low);
  return snprintf(out, sizeof out, long_formats[which], x);
}}

UDONCL_EXPORT int format_float(int which, float x) {{
  return snprintf(out, sizeof out, float_formats[which], x);
}}

UDONCL_EXPORT int format_string(int which) {{
  return snprintf(out, sizeof out, string_formats[which],
                  string_arguments[which]);
}}

UDONCL_EXPORT int format_triple(int which, int a, int b, int c) {{
  return snprintf(out, sizeof out, triple_formats[which], a, b, c);
}}

UDONCL_EXPORT int format_mixed(int which, int a, float f) {{
  return snprintf(out, sizeof out, mixed_formats[which], a,
                  (long long)a << 32, f, 'x');
}}

/* snprintf with a bound: n bytes of out, which clear filled first. */
UDONCL_EXPORT int bounded(int n, int x) {{
  return snprintf(out, (size_t)n, "%d|%s", x, "abc");
}}

UDONCL_EXPORT int unbounded(int x, float f) {{
  return sprintf(out, "%d-%s-%.1f", x, "x", f);
}}

static int forward(char *s, size_t n, const char *format, ...) {{
  va_list ap;
  va_start(ap, format);
  int result = vsnprintf(s, n, format, ap);
  va_end(ap);
  return result;
}}

UDONCL_EXPORT int forwarded(int n, int x) {{
  return forward(out, (size_t)n, "%s=%lld", "big", (long long)x << 32);
}}

static int forward_unbounded(char *s, const char *format, ...) {{
  va_list ap;
  va_start(ap, format);
  int result = vsprintf(s, format, ap);
  va_end(ap);
  return result;
}}

UDONCL_EXPORT int forwarded_unbounded(int x) {{
  return forward_unbounded(out, "%5.2f|%c", (float)x * 0.25f, 'z');
}}

UDONCL_EXPORT int clear(int c) {{
  memset(out, c, sizeof out);
  return 0;
}}

UDONCL_EXPORT int out_word(int index) {{
  int word;
  memcpy(&word, out + 4 * index, 4);
  return word;
}}
'''


# The integer variant (UDONLIBC_PRINTF_INT, UdonLibC::printf_int): the same
# calls name __i_snprintf and __i_sprintf, which format with Picolibc's
# integer vfprintf. A float conversion consumes its double and prints a
# placeholder. (format, int, long long, float, expected)
INTEGER_CASES = [
    ('%d|%lld', '-7|30064771072'), ('%05x|%llx', 'fffffff9|300000000'),
    ('%f|%d', '*float*|-7'), ('%.3e %g|%c', '*float* *float*|x'),
    ('%+d %zu|%-6.3d|', '-7 3|003   |'),
]
INTEGER = r'''
#include <stdio.h>
#include <string.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_printf_integer");

static char out[64];

static const char *const formats[] = {%s};

UDONCL_EXPORT int format_integer(int which, int a, float f) {
  switch (which) {
  case 0:
    return snprintf(out, sizeof out, formats[0], a, (long long)-a << 32);
  case 1:
    return snprintf(out, sizeof out, formats[1], a, (long long)3 << 32);
  case 2:
    return snprintf(out, sizeof out, formats[2], f, a);
  case 3:
    return snprintf(out, sizeof out, formats[3], f, f, 'x');
  default:
    return sprintf(out, formats[4], a, (size_t)3, 3);
  }
}

UDONCL_EXPORT int out_word(int index) {
  int word;
  memcpy(&word, out + 4 * (index & 15), 4);
  return word;
}
'''


# One call of snprintf: the size the program of many calls is compared
# with.
SINGLE = r'''
#include <stdio.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_printf_single");

static char out[16];

UDONCL_EXPORT int format_single(int x) {
  return snprintf(out, sizeof out, "%d", x);
}
'''


# printf, fprintf, vprintf and vfprintf over the Host's own udonlibc_write,
# which captures stdout and stderr and accepts at most `space` bytes in
# total when it is not negative.
STREAMS = r'''
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <udoncl/export.h>
#include <udonlibc/stdio_hooks.h>

UDONCL_PROGRAM("udonlibc_printf_streams");

static char out[128];
static char err[128];
static int out_length;
static int err_length;
static int space = -1;

int udonlibc_write(int fd, const void *buf, size_t n) {
  const char *bytes = buf;
  if (fd != 1 && fd != 2)
    return -1;
  int count = 0;
  while ((size_t)count < n && space != 0) {
    if (space > 0)
      --space;
    if (fd == 1)
      out[out_length++ & 127] = bytes[count];
    else
      err[err_length++ & 127] = bytes[count];
    ++count;
  }
  return count;
}

int udonlibc_read(int fd, void *buf, size_t n) {
  (void)fd;
  (void)buf;
  (void)n;
  return 0;
}

static int forward_printf(const char *format, ...) {
  va_list ap;
  va_start(ap, format);
  int result = vprintf(format, ap);
  va_end(ap);
  return result;
}

static int forward_fprintf(FILE *stream, const char *format, ...) {
  va_list ap;
  va_start(ap, format);
  int result = vfprintf(stream, format, ap);
  va_end(ap);
  return result;
}

static FILE *output(int fd) { return fd == 1 ? stdout : stderr; }

UDONCL_EXPORT int print_case(int x, float f) {
  return printf("%d|%.2f|%s\n", x, f, "ok");
}
UDONCL_EXPORT int eprint_case(int x) { return fprintf(stderr, "e%05x", x); }
UDONCL_EXPORT int vprint_case(int x) {
  return forward_printf("<%*d>", 6, x);
}
UDONCL_EXPORT int vfprint_case(int fd, int x) {
  return forward_fprintf(output(fd), "%2$s:%1$lld", (long long)x * 3, "v");
}
UDONCL_EXPORT int stdin_case(int x) { return fprintf(stdin, "%d", x); }
UDONCL_EXPORT int set_space(int bytes) {
  space = bytes;
  return 0;
}
UDONCL_EXPORT int reset(int fd) {
  out_length = err_length = 0;
  space = -1;
  clearerr(stdin);
  clearerr(stdout);
  clearerr(stderr);
  return fd;
}
UDONCL_EXPORT int error_flag(int fd) {
  return ferror(fd == 0 ? stdin : output(fd));
}
UDONCL_EXPORT int captured_length(int fd) {
  return fd == 1 ? out_length : err_length;
}
UDONCL_EXPORT int captured_word(int fd, int index) {
  int word;
  memcpy(&word, (fd == 1 ? out : err) + 4 * (index & 31), 4);
  return word;
}
'''


def host_source():
    tables = ''.join([
        table('int_formats', [case[0] for case in INT_CASES]),
        table('long_formats', [case[0] for case in LONG_CASES]),
        table('float_formats', [case[0] for case in FLOAT_CASES]),
        table('string_formats', [case[0] for case in STRING_CASES]),
        table('string_arguments', [case[1] for case in STRING_CASES]),
        table('triple_formats', [case[0] for case in TRIPLE_CASES]),
        table('mixed_formats', [case[0] for case in MIXED_CASES]),
    ])
    return HOST.format(tables=tables)


def float_value(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


class Runner:
    """Runs the exports of one program on one heap, so that out keeps its
    bytes from one call to the next."""

    def __init__(self, program, manifest):
        self.program = program
        self.heap = program.initial_heap()
        self.exports = {export['c_symbol']: export
                        for export in manifest['exports']}

    def call(self, symbol, *arguments):
        export = self.exports[symbol]
        for parameter, argument in zip(export['parameters'], arguments):
            self.heap[parameter['heap_slot']] = argument
        self.program.run(export['udon_event'], self.heap, limit=10 ** 7)
        return self.heap[export['result']['heap_slot']]

    def out(self, count):
        """The first `count` bytes of out."""
        words = [self.call('out_word', index)
                 for index in range((count + 3) // 4)]
        data = b''.join(struct.pack('<i', word) for word in words)
        return data[:count]


# The generic path for every call, also those with a constant format.
GENERIC = ['--no-host-printf-expansion']


def compile_program(args, output, name, text, definitions=(), flags=GENERIC):
    """Compiles Host C linked with the UdonLibC link libraries, with the
    udonclc `flags`, and returns its Udon assembly program, its manifest and
    the assembly text."""
    source = output / f'{name}.c'
    source.write_text(text, encoding='utf-8')
    module = output / f'{name}.bc'
    subprocess.run([
        str(args.clang), *HOST_FLAGS,
        *(f'-D{definition}' for definition in args.definition),
        *(f'-D{definition}' for definition in definitions),
        *(f'-I{include}' for include in args.udonlibc_include),
        f'-I{args.include}', str(source), '-o', str(module),
    ], check=True)
    artifact = output / name
    result = subprocess.run([
        str(args.compiler), '--emit-unity-library-bundle', '--host-llvm',
        str(module),
        *(item for library in args.link_library
          for item in ('--host-link-library', str(library))),
        *flags, '-o', str(artifact),
    ], text=True, capture_output=True)
    assert result.returncode == 0, (result.stdout, result.stderr)
    manifest = json.loads((artifact / 'manifest.json').read_text(
        encoding='utf-8'))
    assembly = (artifact / 'host.uasm').read_text(encoding='utf-8')
    initializer = manifest['program'].get('raw_heap_initializer')
    program = Program(
        assembly, manifest['program'].get('raw_heap_slot'),
        (artifact / initializer).read_bytes() if initializer else b'',
        typed_heap_images(artifact, manifest))
    return program, manifest, assembly


def recovered_functions(artifact):
    recovered = (artifact / 'frontend.recovered.mlir').read_text(
        encoding='utf-8')
    return set(re.findall(r'func\.func (?:private )?@([A-Za-z_0-9]+)',
                          recovered))


def latin1(text):
    return text.encode('latin-1')


def check_strings(runner, failures):
    """The string formats: each call's result is the length of the output,
    which out holds with a terminator."""
    def expect(label, expected, result):
        data = runner.out(len(expected) + 1)
        if result != len(expected) or data != latin1(expected) + b'\0':
            failures.append(f'{label}: {result} {data!r}, expected '
                            f'{expected!r}')

    for which, (form, x, expected) in enumerate(INT_CASES):
        expect(f'int {form!r} {x}', expected,
               runner.call('format_int', which, x))
    for which, (form, x, expected) in enumerate(LONG_CASES):
        expect(f'long {form!r} {x}', expected,
               runner.call('format_long', which, signed(x, 32),
                           signed(x >> 32, 32)))
    for which, (form, bits, expected) in enumerate(FLOAT_CASES):
        expect(f'float {form!r} {bits:#010x}', expected,
               runner.call('format_float', which, float_value(bits)))
    for which, (form, _, expected) in enumerate(STRING_CASES):
        expect(f'string {form!r}', expected,
               runner.call('format_string', which))
    for which, (form, values, expected) in enumerate(TRIPLE_CASES):
        expect(f'triple {form!r} {values}', expected,
               runner.call('format_triple', which, *values))
    for which, (form, expected) in enumerate(MIXED_CASES):
        expect(f'mixed {form!r}', expected,
               runner.call('format_mixed', which, 3, 2.5))
    expect('sprintf', '3-x-2.5', runner.call('unbounded', 3, 2.5))
    expect('vsprintf', '-1.25|z', runner.call('forwarded_unbounded', -5))
    expect('vsnprintf', 'big=-4294967296',
           runner.call('forwarded', 100, -1))


def check_bounds(runner, failures):
    """snprintf stores at most n - 1 bytes and a terminator, and returns the
    length of the whole output."""
    full = b'-123|abc'
    for n in [0, 1, 2, 5, 8, 9, 20]:
        runner.call('clear', ord('#'))
        result = runner.call('bounded', n, -123)
        data = runner.out(12)
        stored = full[:max(n - 1, 0)]
        expected = (stored + b'\0' if n else b'') + b'#' * 12
        if result != len(full) or data != expected[:12]:
            failures.append(f'bounded n={n}: {result} {data!r}')
    runner.call('clear', ord('#'))
    result = runner.call('forwarded', 4, 1)
    if result != len('big=4294967296') or runner.out(5) != b'big\0#':
        failures.append(f'vsnprintf n=4: {result} {runner.out(5)!r}')


def captured(runner, fd):
    count = runner.call('captured_length', fd)
    words = [runner.call('captured_word', fd, index)
             for index in range((count + 3) // 4)]
    return b''.join(struct.pack('<i', word) for word in words)[:count]


def check_streams(runner, failures):
    def expect(label, result, expected_result, out, err):
        actual = (result, captured(runner, 1), captured(runner, 2))
        if actual != (expected_result, out, err):
            failures.append(f'{label}: {actual}, expected '
                            f'{(expected_result, out, err)}')

    runner.call('reset', 0)
    expect('printf', runner.call('print_case', -7, 2.5), 11,
           b'-7|2.50|ok\n', b'')
    expect('fprintf', runner.call('eprint_case', 0xab), 6,
           b'-7|2.50|ok\n', b'e000ab')
    expect('vprintf', runner.call('vprint_case', 42), 8,
           b'-7|2.50|ok\n<    42>', b'e000ab')
    expect('vfprintf', runner.call('vfprint_case', 2, -1431655766), 13,
           b'-7|2.50|ok\n<    42>', b'e000abv:-4294967298')
    for fd in (1, 2):
        if runner.call('error_flag', fd):
            failures.append(f'error indicator of {fd} after the writes')
    # A write that fails part of the way ends the conversion with a
    # negative result and sets the error indicator.
    runner.call('reset', 0)
    runner.call('set_space', 3)
    result = runner.call('vfprint_case', 1, 5)
    if result >= 0 or captured(runner, 1) != b'v:1' or not runner.call(
            'error_flag', 1):
        failures.append(f'failed write: {result} {captured(runner, 1)!r}')
    # stdin is not open for writing.
    runner.call('reset', 0)
    result = runner.call('stdin_case', 1)
    if (result != -1 or captured(runner, 1) or captured(runner, 2) or
            runner.call('error_flag', 0)):
        failures.append(f'stdin: {result}')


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

    program, manifest, assembly = compile_program(
        args, output, 'strings', host_source())
    # Picolibc reads a double argument as its bits, so no SystemDouble
    # arithmetic is emitted: the only SystemDouble is the transient of the
    # float-to-double-bits conversion.
    for line in assembly.splitlines():
        if 'EXTERN, "SystemDouble.' in line:
            raise AssertionError(line)
    runner = Runner(program, manifest)
    failures = []
    check_strings(runner, failures)
    check_bounds(runner, failures)

    program, manifest, streams_assembly = compile_program(
        args, output, 'streams', STREAMS)
    check_streams(Runner(program, manifest), failures)

    program, manifest, integer_assembly = compile_program(
        args, output, 'integer', INTEGER % ', '.join(
            c_string(case[0]) for case in INTEGER_CASES),
        ['UDONLIBC_PRINTF_INT'])
    functions = recovered_functions(output / 'integer')
    for name in ['__i_snprintf', '__i_sprintf',
                 '__udonlibc_string_i_vfprintf']:
        if name not in functions:
            failures.append(f'the integer variant does not link {name}')
    for name in ['snprintf', 'vfprintf', '__udonlibc_string_vfprintf',
                 '__dtoa_engine', '__dtox_engine']:
        if name in functions:
            failures.append(f'the integer variant links {name}')
    runner = Runner(program, manifest)
    for which, (form, expected) in enumerate(INTEGER_CASES):
        result = runner.call('format_integer', which, -7, 1.5)
        data = runner.out(len(expected) + 1)
        if result != len(expected) or data != latin1(expected) + b'\0':
            failures.append(f'integer {form!r}: {result} {data!r}, '
                            f'expected {expected!r}')
    # The engines are UDONCL_NOINLINE: a program of many snprintf calls
    # holds one copy of the engine, so it is not much larger than a program
    # of one call (it was ten times larger when every call inlined its own).
    _, _, single_assembly = compile_program(args, output, 'single', SINGLE)
    lines = {name: len(text.splitlines()) for name, text in [
        ('single', single_assembly), ('strings', assembly),
        ('streams', streams_assembly), ('integer', integer_assembly)]}
    print('host_uasm_lines ' + ' '.join(
        f'{name}={count}' for name, count in lines.items()))
    for name in ['strings', 'streams']:
        if lines[name] > 2 * lines['single']:
            failures.append(f'the {name} program has {lines[name]} lines, '
                            f'more than twice the {lines["single"]} of one '
                            'snprintf call: the engine was inlined')
    assert not failures, '\n'.join(failures)
    print('udonlibc_printf=passed')


if __name__ == '__main__':
    main()
