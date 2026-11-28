"""Compare the expansion of constant-format printf calls with the generic path.

udonclc expands a printf, fprintf(stdout), fprintf(stderr), snprintf or
sprintf call whose format is a constant string into calls of the UdonLibC
output primitives (vrc-expand-constant-format-printf). Each Host below is
compiled twice from the same source, with the expansion and with
--no-host-printf-expansion (Picolibc's vfprintf), and every call is run
with the interpreter of udon_uasm.py on both programs: the results, the
bytes of the buffer (including what snprintf leaves untouched past n - 1
bytes and the terminator) and, for the streams, the bytes each stream
received and its error indicator after a write that fails at every byte
must be the same. A few outputs are also compared with fixed strings.

Every call of the string Host is in the scope of the expansion, so its
expanded program links no vfprintf engine and has no va stack; the stream
Host also keeps one float call on the generic path next to the expanded
ones. The integer variant (UdonLibC::printf_int) expands its __i_ names to
the same primitives and the same bytes. A link library emitted with
--emit-host-link-library keeps its snprintf call, which is expanded when a
Host links it with UdonLibC. One expanded snprintf call is much smaller
than the generic one.
"""

import argparse
from pathlib import Path
import shutil
import struct
import subprocess
import types

from udonlibc_printf import (GENERIC, Runner, compile_program, latin1,
                             recovered_functions)
from udon_uasm import HOST_FLAGS, signed

# (function, format, arguments): the arguments are C expressions of the
# export's ints a and b, the long long ll and the string s.
STRING_CASES = [
    ('snprintf', '%d', 'a'), ('snprintf', '%i', 'a'), ('snprintf', '%u', 'a'),
    ('snprintf', '%x', 'a'), ('snprintf', '%X', 'a'), ('snprintf', '%o', 'a'),
    ('snprintf', '%#x', 'a'), ('snprintf', '%#X', 'a'),
    ('snprintf', '%#o', 'a'), ('snprintf', '%5d', 'a'),
    ('snprintf', '%-5d|', 'a'), ('snprintf', '%05d', 'a'),
    ('snprintf', '%+d', 'a'), ('snprintf', '% d', 'a'),
    ('snprintf', '%+05d', 'a'), ('snprintf', '%#05x', 'a'),
    ('snprintf', '%.3d', 'a'), ('snprintf', '%05.3d', 'a'),
    ('snprintf', '%.0d', 'a'), ('snprintf', '%#.0o', 'a'),
    ('snprintf', "%'d", 'a'), ('snprintf', '%hd', 'a'),
    ('snprintf', '%hhu', 'a'), ('snprintf', '%hhx', 'a'),
    ('snprintf', '%hhd', 'a'), ('snprintf', '%hu', 'a'),
    ('snprintf', '%zu', 'a'), ('snprintf', '%td', 'a'),
    ('snprintf', '%c', 'a'), ('snprintf', '%3c', 'a'),
    ('snprintf', '%-3c|', 'a'), ('snprintf', '%p', '(void *)(intptr_t)a'),
    ('snprintf', '[%d%%]', 'a'), ('snprintf', '%%', ''),
    ('snprintf', 'plain text', ''), ('snprintf', '', ''),
    ('snprintf', 'x', ''), ('snprintf', 'ab%dcd%%ef', 'a'),
    ('snprintf', '%*d|', 'b, a'), ('snprintf', '%-*d|', 'b, a'),
    ('snprintf', '%.*d', 'b, a'), ('snprintf', '%*.*d', 'b, b, a'),
    ('snprintf', '%*.*s|', 'b, b, s'), ('snprintf', '%-*.*s|', 'b, b, s'),
    ('snprintf', '%.*c|', 'b, a'), ('snprintf', '%s', 's'),
    ('snprintf', '%.3s', 's'), ('snprintf', '%10s', 's'),
    ('snprintf', '%-10s|', 's'), ('snprintf', '%5.3s', 's'),
    ('snprintf', '%s|%5.3s', '(const char *)0, (const char *)0'),
    ('snprintf', '%lld', 'll'), ('snprintf', '%llx', 'll'),
    ('snprintf', '%llo', 'll'), ('snprintf', '%llu', 'll'),
    ('snprintf', '%ld', 'll'), ('snprintf', '%jd', 'll'),
    ('snprintf', '%#llX', 'll'), ('snprintf', '%-+24lld|', 'll'),
    ('snprintf', '%024lld', 'll'), ('snprintf', '% .20lli', 'll'),
    ('snprintf', '%d %u %x %c %s %lld!', 'a, a, a, a, s, ll'),
    ('sprintf', '%d', 'a'), ('sprintf', '<%-6s|%+.2d>', 's, b'),
    ('sprintf', '%#llo', 'll'), ('sprintf', '', ''),
]
# (a, b, ll): b is also the `*` width and precision, and picks s.
VALUES = [
    (-123456, 4, -1311768467463790320), (0, 0, 0), (42, -7, 4294967296),
    (-2147483648, 13, -9223372036854775808), (255, 30, 9223372036854775807),
]
# snprintf sizes: everything, a part, only the terminator and nothing.
SIZES = [96, 5, 1, 0]
# Outputs of the first values (s is "hello").
EXPECTED = {
    '%d': '-123456', '%#x': '0xfffe1dc0', '%*d|': '-123456|',
    '%-*.*s|': 'hell|', '%lld': '-1311768467463790320', '%p': '0xfffe1dc0',
    '[%d%%]': '[-123456%]', '%s|%5.3s': '(null)|  (nu',
}


def c_literal(text):
    escaped = ''.join(
        ch if ch.isalnum() or ch in " %$*.#+-|<>[]!'" else f'\\x{ord(ch):02x}'
        for ch in text)
    return f'"{escaped}"'


def call_text(function, form, arguments):
    destination = 'out, (size_t)n, ' if function == 'snprintf' else 'out, '
    rest = f', {arguments}' if arguments else ''
    return f'{function}({destination}{c_literal(form)}{rest})'


STRINGS = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_printf_expand");

/* The formatted bytes, which out_word reads back. */
static char out[96];

static const char *text(int which) {
  switch (which & 3) {
  case 0:
    return "hello";
  case 1:
    return "";
  case 2:
    return "a b c d e f";
  default:
    return "xy";
  }
}

UDONCL_EXPORT int format_case(int which, int a, int b, int low, int high,
                              int n) {
  long long ll = (long long)(((unsigned long long)(unsigned)high << 32) |
                             (unsigned)low);
  const char *s = text(b);
  switch (which) {
%(cases)s
  default:
    return -1000;
  }
}

UDONCL_EXPORT int clear(int c) {
  memset(out, c, sizeof out);
  return 0;
}

UDONCL_EXPORT int out_word(int index) {
  int word;
  memcpy(&word, out + 4 * (index & 31), 4);
  return word;
}
'''

# (format call, arguments): printf and fprintf on the streams; the last
# keeps the generic path (a float conversion) in both programs.
STREAM_CASES = [
    'printf("x=%d\\n", a)', 'printf("%s|%5.2s|%c", s, s, 122)',
    'fprintf(stderr, "%#llx:%u", ll, a)',
    'fprintf(stdout, "%-8d|%+.3d", a, b)',
    'printf("plain text")', 'printf("%%")', 'printf("")',
    'fprintf(stderr, "%c", a)', 'printf("%d|%.1f", a, (float)a * 0.5f)',
]
STREAMS = r'''
#include <stdio.h>
#include <string.h>
#include <udoncl/export.h>
#include <udonlibc/stdio_hooks.h>

UDONCL_PROGRAM("udonlibc_printf_expand_streams");

static char out[128];
static char err[128];
static int out_length;
static int err_length;
static int space = -1;

/* Captures stdout and stderr and accepts at most `space` bytes in total
   when it is not negative. */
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

UDONCL_EXPORT int print_case(int which, int a, int b, int low, int high) {
  long long ll = (long long)(((unsigned long long)(unsigned)high << 32) |
                             (unsigned)low);
  const char *s = b ? "hello" : "";
  switch (which) {
%(cases)s
  default:
    return -1000;
  }
}

UDONCL_EXPORT int reset(int bytes) {
  out_length = err_length = 0;
  space = bytes;
  clearerr(stdout);
  clearerr(stderr);
  return 0;
}
UDONCL_EXPORT int error_flags(int unused) {
  (void)unused;
  return ferror(stdout) | ferror(stderr) << 1;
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

# A link library that formats with a constant format, and a Host that
# calls it.
LIBRARY = r'''
#include <stdio.h>

int format_reading(char *buffer, int size, int value) {
  return snprintf(buffer, (size_t)size, "t=%+05d|%s", value,
                  value < 0 ? "low" : "ok");
}
'''
LIBRARY_HOST = r'''
#include <string.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_printf_expand_library");

int format_reading(char *buffer, int size, int value);

static char out[96];

UDONCL_EXPORT int reading(int value, int n) {
  memset(out, '#', sizeof out);
  return format_reading(out, n, value);
}

UDONCL_EXPORT int out_word(int index) {
  int word;
  memcpy(&word, out + 4 * (index & 15), 4);
  return word;
}
'''

SINGLE = r'''
#include <stdio.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_printf_expand_single");

static char out[16];

UDONCL_EXPORT int format_single(int x) {
  return snprintf(out, sizeof out, "%d", x);
}
'''


def strings_source():
    cases = '\n'.join(
        f'  case {which}:\n    return {call_text(*case)};'
        for which, case in enumerate(STRING_CASES))
    return STRINGS % {'cases': cases}


def streams_source():
    cases = '\n'.join(f'  case {which}:\n    return {case};'
                      for which, case in enumerate(STREAM_CASES))
    return STREAMS % {'cases': cases}


def string_outputs(runner):
    """Every case with every value and size: the result and the bytes of
    the buffer, which starts filled with '#', up to three past the
    output."""
    outputs = []
    for which, (function, _, _) in enumerate(STRING_CASES):
        for a, b, ll in VALUES:
            for n in SIZES if function == 'snprintf' else SIZES[:1]:
                runner.call('clear', ord('#'))
                result = runner.call('format_case', which, a, b,
                                     signed(ll, 32), signed(ll >> 32, 32), n)
                outputs.append((which, a, n, result,
                                runner.out(min(80, max(result, 0) + 4))))
    return outputs


def captured(runner, fd):
    count = runner.call('captured_length', fd)
    words = [runner.call('captured_word', fd, index)
             for index in range((count + 3) // 4)]
    return b''.join(struct.pack('<i', word) for word in words)[:count]


def stream_outputs(runner):
    """Every case, with every limit of the bytes the hook accepts up to the
    whole output: the result, the bytes of each stream and the error
    indicators."""
    outputs = []
    for which in range(len(STREAM_CASES)):
        for a, b, ll in VALUES[:3]:
            arguments = (which, a, b, signed(ll, 32), signed(ll >> 32, 32))
            runner.call('reset', -1)
            whole = runner.call('print_case', *arguments)
            for space in [-1, *range(max(whole, 0) + 1)]:
                runner.call('reset', space)
                result = runner.call('print_case', *arguments)
                outputs.append((which, a, space, result, captured(runner, 1),
                                captured(runner, 2),
                                runner.call('error_flags', 0)))
    return outputs


def compare(label, expanded, generic, failures):
    if len(expanded) != len(generic):
        failures.append(f'{label}: {len(expanded)} and {len(generic)} calls')
        return
    for left, right in zip(expanded, generic):
        if left != right:
            failures.append(f'{label}: expanded {left}, generic {right}')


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
    failures = []
    lines = {}

    def build(name, text, definitions=(), expand=True):
        program, manifest, assembly = compile_program(
            args, output, name, text, definitions, [] if expand else GENERIC)
        lines[name] = len(assembly.splitlines())
        return Runner(program, manifest), assembly

    # The string Host, expanded and generic, in both variants.
    results = {}
    for variant, definitions in [('double', ()),
                                 ('integer', ['UDONLIBC_PRINTF_INT'])]:
        for expand in (True, False):
            name = f'strings_{variant}_{"expanded" if expand else "generic"}'
            runner, assembly = build(name, strings_source(), definitions,
                                     expand)
            results[name] = string_outputs(runner)
            functions = recovered_functions(output / name)
            engine = ('__udonlibc_string_i_vfprintf' if definitions else
                      '__udonlibc_string_vfprintf')
            if expand:
                linked = functions & {
                    'snprintf', 'sprintf', 'vsnprintf', 'vsprintf', engine,
                    '__i_snprintf', '__i_sprintf', 'vfprintf'}
                if linked:
                    failures.append(f'{name} links {sorted(linked)}')
                if '__vrc_va_stack' in assembly:
                    failures.append(f'{name} has a va stack')
            elif engine not in functions:
                failures.append(f'{name} does not link {engine}')
        compare(f'strings {variant}', results[f'strings_{variant}_expanded'],
                results[f'strings_{variant}_generic'], failures)
    compare('strings integer and double', results['strings_integer_expanded'],
            results['strings_double_expanded'], failures)
    for which, a, n, result, data in results['strings_double_expanded']:
        form = STRING_CASES[which][1]
        if a == VALUES[0][0] and n == SIZES[0] and form in EXPECTED:
            expected = latin1(EXPECTED[form]) + b'\0'
            if result != len(expected) - 1 or not data.startswith(expected):
                failures.append(f'{form!r}: {result} {data!r}, expected '
                                f'{expected!r}')

    # The stream Host: the hook fails at every byte of each output.
    streams = {}
    for expand in (True, False):
        name = f'streams_{"expanded" if expand else "generic"}'
        runner, _ = build(name, streams_source(), expand=expand)
        streams[name] = stream_outputs(runner)
    compare('streams', streams['streams_expanded'], streams['streams_generic'],
            failures)
    first = streams['streams_expanded'][0]
    if first[3:6] != (10, b'x=-123456\n', b''):
        failures.append(f'printf: {first}')

    # A link library is expanded when it is linked.
    source = output / 'library.c'
    source.write_text(LIBRARY, encoding='utf-8')
    subprocess.run([
        str(args.clang), *HOST_FLAGS,
        *(f'-D{definition}' for definition in args.definition),
        *(f'-I{include}' for include in args.udonlibc_include),
        f'-I{args.include}', str(source), '-o', str(output / 'library.bc'),
    ], check=True)
    subprocess.run([
        str(args.compiler), '--emit-host-link-library', '--host-llvm',
        str(output / 'library.bc'), '-o', str(output / 'library.mlirbc'),
    ], check=True)
    library_args = types.SimpleNamespace(**vars(args))
    library_args.link_library = [*args.link_library,
                                 output / 'library.mlirbc']
    readings = {}
    for expand in (True, False):
        name = f'library_{"expanded" if expand else "generic"}'
        program, manifest, _ = compile_program(
            library_args, output, name, LIBRARY_HOST, (),
            [] if expand else GENERIC)
        runner = Runner(program, manifest)
        readings[name] = []
        for value in (-42, 7, 123456):
            for n in (96, 4, 1, 0):
                result = runner.call('reading', value, n)
                readings[name].append(
                    (value, n, result, runner.out(min(64, result + 4))))
        functions = recovered_functions(output / name)
        if expand and functions & {'snprintf', '__udonlibc_string_vfprintf'}:
            failures.append(f'{name} links the generic snprintf')
        if not expand and '__udonlibc_string_vfprintf' not in functions:
            failures.append(f'{name} does not link the engine')
    compare('library', readings['library_expanded'],
            readings['library_generic'], failures)
    if readings['library_expanded'][0][2:] != (11, b't=-0042|low\0###'):
        failures.append(f'library: {readings["library_expanded"][0]}')

    # One snprintf call: the expansion holds no engine.
    for variant, definitions in [('double', ()),
                                 ('integer', ['UDONLIBC_PRINTF_INT'])]:
        for expand in (True, False):
            build(f'single_{variant}_{"expanded" if expand else "generic"}',
                  SINGLE, definitions, expand)
        expanded = lines[f'single_{variant}_expanded']
        generic = lines[f'single_{variant}_generic']
        if 2 * expanded > generic:
            failures.append(f'one expanded {variant} snprintf has {expanded} '
                            f'lines, more than half the {generic} of the '
                            'generic one')
    print('host_uasm_lines ' + ' '.join(
        f'{name}={count}' for name, count in lines.items()))
    assert not failures, '\n'.join(failures[:40])
    print('udonlibc_printf_expand=passed')


if __name__ == '__main__':
    main()
