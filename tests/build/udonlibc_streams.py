"""Compile Host C with UdonLibC user streams and run it in Udon.

A user stream is a FILE whose put, get and flush functions do its I/O
(FDEV_SETUP_STREAM, fdevopen); the standard streams keep the stdio hooks.
Each Host below links the UdonLibC link libraries, defines the hooks over
capture buffers and has a user stream whose put appends to a buffer, whose
get reads from one and whose flush counts its calls. Its Udon assembly runs
with the interpreter of udon_uasm.py, with the constant-format printf
expansion on, and every byte is compared with the expected one.

- `direct`: fputc, fputs, fwrite, fgetc, fgets, feof and fflush on the user
  stream, and printf and fprintf(stderr) with constant formats, which are
  expanded: the program links no vfprintf. fflush(NULL) flushes only the
  standard streams.
- `printf`: fprintf and vfprintf to the user stream with constant formats
  stay on the generic path (vfprintf), next to an expanded printf.
- `opened`: a stream from fdevopen, with UdonLibC's arena compiled into the
  Host, written with fprintf (vfprintf) and read, then closed with fclose.
"""

import argparse
from pathlib import Path
import shutil

from udonlibc_printf import Runner, compile_program, recovered_functions

ROOT = Path(__file__).resolve().parents[2]

# The hooks, the user stream and the accessors of every Host.
PRELUDE = '''\
#include <stdarg.h>
#include <stdio.h>
#include <udoncl/export.h>
#include <udonlibc/stdio_hooks.h>

UDONCL_PROGRAM("udonlibc_streams");

/* What the hooks received for stdout and stderr. The indices are masked,
 * so every access is in bounds. */
static char std_out[64], std_err[64];
static int std_out_size, std_err_size;

int udonlibc_write(int fd, const void *buf, size_t n) {
  if (fd != 1 && fd != 2)
    return -1;
  const char *bytes = buf;
  for (size_t i = 0; i < n; ++i) {
    if (fd == 1)
      std_out[std_out_size++ & 63] = bytes[i];
    else
      std_err[std_err_size++ & 63] = bytes[i];
  }
  return (int)n;
}

int udonlibc_read(int fd, void *buf, size_t n) {
  (void)fd;
  (void)buf;
  (void)n;
  return 0;
}

/* The user stream: put appends to out, get reads input and flush counts
 * its calls. */
static char out[64];
static int out_size;
static char input[16];
static int input_size, input_position;
static int flushes;

static int put_out(char c, FILE *stream) {
  (void)stream;
  if (out_size == (int)sizeof out)
    return _FDEV_ERR;
  out[out_size++ & 63] = c;
  return (unsigned char)c;
}

/* Like the get of Picolibc's buffered stdin, it flushes stdout first: the
 * flush of a standard stream makes no indirect call, so the get is not
 * recursive. */
static int get_input(FILE *stream) {
  (void)stream;
  fflush(stdout);
  if (input_position == input_size)
    return _FDEV_EOF;
  return (unsigned char)input[input_position++ & 15];
}

static int count_flush(FILE *stream) {
  (void)stream;
  ++flushes;
  return 0;
}

UDONCL_EXPORT int reset(int unused) {
  (void)unused;
  out_size = input_size = input_position = flushes = 0;
  std_out_size = std_err_size = 0;
  return 0;
}

UDONCL_EXPORT int set_input(int index, int c) {
  input[index & 15] = (char)c;
  input_size = index + 1;
  return 0;
}

UDONCL_EXPORT int out_length(int unused) {
  (void)unused;
  return out_size;
}

UDONCL_EXPORT int out_byte(int index) {
  return (unsigned char)out[index & 63];
}

UDONCL_EXPORT int captured_length(int fd) {
  return fd == 1 ? std_out_size : std_err_size;
}

UDONCL_EXPORT int captured_byte(int fd, int index) {
  return (unsigned char)(fd == 1 ? std_out : std_err)[index & 63];
}

UDONCL_EXPORT int flush_count(int unused) {
  (void)unused;
  return flushes;
}

/* printf and fprintf(stderr) with constant formats, which are expanded. */
UDONCL_EXPORT int std_print(int x) {
  if (printf("std=%d\\n", x) < 0)
    return -1;
  return fprintf(stderr, "err=%x", (unsigned)x);
}
'''

DIRECT = PRELUDE + '''
static FILE user =
    FDEV_SETUP_STREAM(put_out, get_input, count_flush, _FDEV_SETUP_RW);

UDONCL_EXPORT int user_write(int c) {
  if (fputc(c, &user) != (unsigned char)c || fputs("-ab", &user) == EOF)
    return -1;
  return (int)fwrite("xyz", 1, 3, &user);
}

/* The first byte, then the rest of the line, as base-256 digits. */
UDONCL_EXPORT int user_read(int unused) {
  (void)unused;
  int first = fgetc(&user);
  char line[4];
  if (!fgets(line, sizeof line, &user))
    return first;
  int value = first;
  for (int i = 0; line[i]; ++i)
    value = value * 256 + (unsigned char)line[i];
  return value;
}

UDONCL_EXPORT int user_state(int unused) {
  (void)unused;
  return feof(&user) | ferror(&user) << 1;
}

UDONCL_EXPORT int user_clear(int unused) {
  (void)unused;
  clearerr(&user);
  return 0;
}

UDONCL_EXPORT int user_flush(int unused) {
  (void)unused;
  return fflush(&user);
}

UDONCL_EXPORT int flush_all(int unused) {
  (void)unused;
  return fflush(NULL);
}
'''

PRINTF = PRELUDE + '''
static FILE user =
    FDEV_SETUP_STREAM(put_out, get_input, count_flush, _FDEV_SETUP_WRITE);

/* A constant format, which stays on the generic path for a user stream. */
UDONCL_EXPORT int user_printf(int x) {
  return fprintf(&user, "x=%d|%s|%c", x, "ab", 'z');
}

static int forward(FILE *stream, const char *format, ...) {
  va_list ap;
  va_start(ap, format);
  int result = vfprintf(stream, format, ap);
  va_end(ap);
  return result;
}

UDONCL_EXPORT int user_vprintf(int x) {
  return forward(&user, "<%5x>", (unsigned)x);
}
'''

OPENED = '#define UDONLIBC_HEAP_BYTES 1024\n' + PRELUDE + '''
static FILE *opened;

UDONCL_EXPORT int open_stream(int unused) {
  (void)unused;
  opened = fdevopen(put_out, get_input, count_flush);
  return opened != NULL;
}

UDONCL_EXPORT int opened_printf(int x) {
  return fprintf(opened, "[%d]", x);
}

UDONCL_EXPORT int opened_getc(int unused) {
  (void)unused;
  return fgetc(opened);
}

UDONCL_EXPORT int close_stream(int unused) {
  (void)unused;
  return fclose(opened);
}
''' + (ROOT / 'libraries/udonlibc/host/heap.c').read_text(encoding='utf-8')


def user_output(runner):
    return bytes(runner.call('out_byte', index)
                 for index in range(runner.call('out_length', 0)))


def std_output(runner, fd):
    count = runner.call('captured_length', fd)
    return bytes(runner.call('captured_byte', fd, index)
                 for index in range(count))


def feed(runner, text):
    for index, c in enumerate(text):
        runner.call('set_input', index, c)


def expect(failures, label, actual, expected):
    if actual != expected:
        failures.append(f'{label}: {actual!r}, expected {expected!r}')


def check_std(runner, failures):
    """The standard streams keep the hooks."""
    expect(failures, 'std_print', runner.call('std_print', 255), 6)
    expect(failures, 'stdout', std_output(runner, 1), b'std=255\n')
    expect(failures, 'stderr', std_output(runner, 2), b'err=ff')


def check_direct(runner, failures):
    runner.call('reset', 0)
    expect(failures, 'user_write', runner.call('user_write', 0x141), 3)
    expect(failures, 'user output', user_output(runner), b'A-abxyz')
    feed(runner, b'qr\ns')
    expect(failures, 'user_read', runner.call('user_read', 0),
           (ord('q') << 16) | (ord('r') << 8) | ord('\n'))
    expect(failures, 'user_read at the end', runner.call('user_read', 0),
           ord('s'))
    expect(failures, 'end of file', runner.call('user_state', 0), 1)
    expect(failures, 'user_read after the end', runner.call('user_read', 0),
           -1)
    runner.call('user_clear', 0)
    expect(failures, 'user_flush', runner.call('user_flush', 0), 0)
    expect(failures, 'flushes', runner.call('flush_count', 0), 1)
    check_std(runner, failures)
    expect(failures, 'flush_all', runner.call('flush_all', 0), 0)
    expect(failures, 'flushes after fflush(NULL)',
           runner.call('flush_count', 0), 1)
    expect(failures, 'user output after std', user_output(runner),
           b'A-abxyz')


def check_printf(runner, failures):
    runner.call('reset', 0)
    expect(failures, 'user_printf', runner.call('user_printf', -42), 10)
    expect(failures, 'user_vprintf', runner.call('user_vprintf', 0xabc), 7)
    expect(failures, 'printf output', user_output(runner),
           b'x=-42|ab|z<  abc>')
    check_std(runner, failures)
    expect(failures, 'printf output after std', user_output(runner),
           b'x=-42|ab|z<  abc>')


def check_opened(runner, failures):
    runner.call('reset', 0)
    expect(failures, 'open_stream', runner.call('open_stream', 0), 1)
    expect(failures, 'opened_printf', runner.call('opened_printf', 77), 4)
    expect(failures, 'opened output', user_output(runner), b'[77]')
    feed(runner, b'k')
    expect(failures, 'opened_getc', runner.call('opened_getc', 0), ord('k'))
    expect(failures, 'opened_getc at the end',
           runner.call('opened_getc', 0), -1)
    expect(failures, 'close_stream', runner.call('close_stream', 0), 0)
    expect(failures, 'flushes of fclose', runner.call('flush_count', 0), 1)
    expect(failures, 'reopen', runner.call('open_stream', 0), 1)
    check_std(runner, failures)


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

    for name, source, check in [('direct', DIRECT, check_direct),
                                ('printf', PRINTF, check_printf),
                                ('opened', OPENED, check_opened)]:
        program, manifest, _ = compile_program(args, output, name, source,
                                               flags=[])
        functions = recovered_functions(output / name)
        # The constant formats on stdout and stderr are expanded; a call
        # with a user stream keeps vfprintf.
        if (name != 'direct') != ('vfprintf' in functions):
            failures.append(f'{name}: vfprintf linked: '
                            f'{"vfprintf" in functions}')
        if '__udonlibc_print_int32' not in functions:
            failures.append(f'{name}: printf(stdout) was not expanded')
        check(Runner(program, manifest), failures)
    assert not failures, '\n'.join(failures)
    print('udonlibc_streams=passed')


if __name__ == '__main__':
    main()
