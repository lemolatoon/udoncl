// Behavior of the UdonLibC <stdio.h> functions over the link-time I/O hooks
// udonlibc_write, udonlibc_read and udonlibc_flush. This file defines the
// hooks: they record what each stream writes and which streams are flushed,
// can accept fewer bytes or fail, and read a scripted input.

#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <udonlibc/stdio_hooks.h>

#include "../../../libraries/udonlibc/src/stdio/print.h"
#include "udonlibc_test.h"

// What udonlibc_write received for each file descriptor.
static char written[3][64];
static int written_size[3];
static int write_calls;
// The most bytes one udonlibc_write call accepts, or -1 for all of them.
static int write_chunk;
// The bytes udonlibc_write accepts in total before it returns 0, or -1.
static int write_space;
// udonlibc_write and udonlibc_read fail with -1.
static int write_fails;
static int read_fails;
static int read_calls;
static const char *input;
static int input_size;
// The file descriptors udonlibc_flush was called with, in order.
static int flushed[4];
static int flush_calls;
// udonlibc_flush fails with -1.
static int flush_fails;

int udonlibc_write(int fd, const void *buf, size_t n) {
  ++write_calls;
  if (write_fails || fd < 1 || fd > 2)
    return -1;
  int count = (int)n;
  if (write_chunk >= 0 && count > write_chunk)
    count = write_chunk;
  if (write_space >= 0 && count > write_space)
    count = write_space;
  if (write_space >= 0)
    write_space -= count;
  memcpy(written[fd] + written_size[fd], buf, (size_t)count);
  written_size[fd] += count;
  return count;
}

int udonlibc_read(int fd, void *buf, size_t n) {
  ++read_calls;
  if (read_fails || fd != 0)
    return -1;
  int count = (int)n < input_size ? (int)n : input_size;
  memcpy(buf, input, (size_t)count);
  input += count;
  input_size -= count;
  return count;
}

int udonlibc_flush(int fd) {
  if (flush_calls < 4)
    flushed[flush_calls] = fd;
  ++flush_calls;
  return flush_fails ? -1 : 0;
}

static void reset(void) {
  memset(written, 0, sizeof written);
  written_size[0] = written_size[1] = written_size[2] = 0;
  write_calls = read_calls = 0;
  write_chunk = write_space = -1;
  write_fails = read_fails = 0;
  flush_calls = flush_fails = 0;
  input = "";
  input_size = 0;
  clearerr(stdin);
  clearerr(stdout);
  clearerr(stderr);
}

static void feed(const char *text, int size) {
  input = text;
  input_size = size;
}

// What `fd` received, compared with the NUL-terminated `expected`.
static int wrote(int fd, const char *expected) {
  return written_size[fd] == (int)strlen(expected) &&
         memcmp(written[fd], expected, strlen(expected)) == 0;
}

static void check_streams(void) {
  reset();
  CHECK(stdin != stdout && stdout != stderr && stdin != stderr);
  CHECK(!feof(stdin) && !ferror(stdin));
  CHECK(!feof(stdout) && !ferror(stdout));
  CHECK(EOF < 0);
}

// The streams are layout-compatible with Picolibc's struct __file, which
// Picolibc's vfprintf reads: the flags byte follows the 16-bit unget buffer
// and holds __SRD (1) for stdin and __SWR (2) for stdout and stderr, and the
// put, get and flush pointers after it are null.
static void check_layout(void) {
  reset();
  const FILE *streams[] = {stdin, stdout, stderr};
  for (int fd = 0; fd < 3; ++fd) {
    const unsigned char *bytes = (const unsigned char *)streams[fd];
    CHECK(bytes[2] == (fd == 0 ? 0x01 : 0x02));
    void *const *functions = (void *const *)(bytes + sizeof(void *));
    CHECK(!functions[0] && !functions[1] && !functions[2]);
  }
  // Setting and clearing the indicators keeps the open mode.
  putchar('a');
  write_fails = 1;
  CHECK(putchar('a') == EOF);
  CHECK(((const unsigned char *)stdout)[2] == (0x02 | 0x04));
  clearerr(stdout);
  CHECK(((const unsigned char *)stdout)[2] == 0x02);
}

static void check_output(void) {
  reset();
  CHECK(putchar('A') == 'A');
  // fputc and putc write the value converted to unsigned char.
  CHECK(fputc(0x1ff, stdout) == 0xff);
  CHECK(putc('b', stdout) == 'b');
  CHECK(written_size[1] == 3 && written[1][0] == 'A' &&
        (unsigned char)written[1][1] == 0xff && written[1][2] == 'b');

  reset();
  CHECK(puts("hi") >= 0);
  CHECK(fputs("err", stderr) >= 0);
  CHECK(fputs("", stdout) >= 0);
  CHECK(wrote(1, "hi\n"));
  CHECK(wrote(2, "err"));
  CHECK(written_size[0] == 0);

  reset();
  CHECK(fwrite("abcdef", 2, 3, stdout) == 3);
  CHECK(wrote(1, "abcdef"));
  // Nothing is written for a zero size or count.
  write_calls = 0;
  CHECK(fwrite("abcdef", 0, 3, stdout) == 0);
  CHECK(fwrite("abcdef", 2, 0, stdout) == 0);
  CHECK(write_calls == 0);
  CHECK(!ferror(stdout));

  // UdonLibC buffers nothing: fflush asks the backend to flush the stream
  // with udonlibc_flush, and a null stream flushes stdout and stderr.
  CHECK(fflush(stdout) == 0);
  CHECK(fflush(stderr) == 0);
  CHECK(flush_calls == 2 && flushed[0] == 1 && flushed[1] == 2);
  flush_calls = 0;
  CHECK(fflush(NULL) == 0);
  CHECK(flush_calls == 2 && flushed[0] == 1 && flushed[1] == 2);
  CHECK(wrote(1, "abcdef"));
  CHECK(!ferror(stdout) && !ferror(stderr));
  // A failed flush returns EOF and sets the error indicator of the stream.
  flush_fails = 1;
  CHECK(fflush(stderr) == EOF);
  CHECK(ferror(stderr) && !ferror(stdout));
  CHECK(fflush(NULL) == EOF);
  CHECK(ferror(stdout));
}

static void check_short_writes(void) {
  // A hook that accepts fewer bytes is called again for the rest.
  reset();
  write_chunk = 2;
  CHECK(fwrite("abcde", 1, 5, stdout) == 5);
  CHECK(puts("xyz") >= 0);
  CHECK(wrote(1, "abcdexyz\n"));
  CHECK(!ferror(stdout));

  // A hook that accepts no more bytes (returns 0) ends the write: fwrite
  // returns the complete elements written and sets the error indicator.
  reset();
  write_space = 4;
  CHECK(fwrite("abcdef", 1, 6, stdout) == 4);
  CHECK(ferror(stdout) && !feof(stdout));
  CHECK(wrote(1, "abcd"));
  reset();
  write_space = 3;
  CHECK(fwrite("abcdef", 2, 3, stdout) == 1);
  CHECK(ferror(stdout));
  reset();
  write_space = 2;
  CHECK(puts("abc") == EOF);
  CHECK(ferror(stdout));
  clearerr(stdout);
  CHECK(!ferror(stdout));
  reset();
  write_space = 3;
  // puts fails if the newline cannot be written.
  CHECK(puts("abc") == EOF);
  CHECK(fputs("x", stderr) == EOF);
  CHECK(fputc('x', stderr) == EOF);
  CHECK(ferror(stderr) && ferror(stdout));
}

static void check_write_errors(void) {
  reset();
  write_fails = 1;
  CHECK(putchar('a') == EOF);
  CHECK(ferror(stdout));
  CHECK(fputs("a", stderr) == EOF);
  CHECK(fwrite("ab", 1, 2, stderr) == 0);
  CHECK(ferror(stderr));
  // Writing stdin reaches the hook with file descriptor 0, which fails.
  reset();
  CHECK(fputc('a', stdin) == EOF);
  CHECK(ferror(stdin));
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

// printf, fprintf, vprintf and vfprintf write through udonlibc_write and
// return the bytes written.
static void check_printf(void) {
  reset();
  CHECK(printf("%d-%s", 42, "ok") == 5);
  CHECK(fprintf(stderr, "[%5.1f]", 2.5f) == 7);
  CHECK(fprintf(stdout, "%c%%\n", 'x') == 3);
  CHECK(wrote(1, "42-okx%\n"));
  CHECK(wrote(2, "[  2.5]"));
  CHECK(printf("") == 0);
  CHECK(forward_printf("%2$s%1$lld", -4294967296LL, "v") == 12);
  CHECK(forward_fprintf(stderr, "%x", 0xabcu) == 3);
  CHECK(wrote(1, "42-okx%\nv-4294967296"));
  CHECK(wrote(2, "[  2.5]abc"));
  CHECK(!ferror(stdout) && !ferror(stderr));

  // A failed write ends the conversion: the result is negative and the
  // error indicator of the stream is set.
  reset();
  write_space = 3;
  CHECK(printf("%s", "hello") < 0);
  CHECK(ferror(stdout));
  CHECK(wrote(1, "hel"));
  reset();
  write_fails = 1;
  CHECK(fprintf(stderr, "x") < 0);
  CHECK(ferror(stderr));
  // A short write is completed by another call.
  reset();
  write_chunk = 1;
  CHECK(printf("%05d", 12) == 5);
  CHECK(wrote(1, "00012"));
  // stdin is not open for writing: vfprintf returns EOF and writes nothing.
  reset();
  CHECK(fprintf(stdin, "x") == EOF);
  CHECK(write_calls == 0 && !ferror(stdin));
}

// The stream output primitives of the constant-format printf expansion
// (print.h) write the bytes that fprintf writes for the same format, return
// the same count, and on a failed write end the output at the same byte
// with -1 and the error indicator set: every later primitive of the call
// writes nothing.
static int print_sequence(FILE *stream) {
  int count = __udonlibc_print_text(stream, 0, "id=", 3);
  count = __udonlibc_print_int32(stream, count, (uint32_t)-42, 6, 3,
                                 UDONLIBC_PRINT_SIGNED |
                                     10 << UDONLIBC_PRINT_BASE_SHIFT);
  count = __udonlibc_print_char(stream, count, ' ', 0, 0);
  count = __udonlibc_print_string(stream, count, "name", -6, 3, 0);
  count = __udonlibc_print_int64(stream, count, 0x123456789ULL, 0, -1,
                                 UDONLIBC_PRINT_ALT | UDONLIBC_PRINT_UPPER |
                                     16 << UDONLIBC_PRINT_BASE_SHIFT);
  return __udonlibc_print_char(stream, count, '\n', 0, 0);
}

static void check_print_primitives(void) {
  static const char format[] = "id=%6.3d %-6.3s%#llX\n";
  static const char output[] = "id=  -042 nam   0X123456789\n";
  reset();
  CHECK(print_sequence(stdout) == (int)strlen(output));
  CHECK(print_sequence(stderr) == (int)strlen(output));
  CHECK(wrote(1, output) && wrote(2, output));
  CHECK(fprintf(stdout, format, -42, "name", 0x123456789ULL) ==
        (int)strlen(output));
  CHECK(written_size[1] == 2 * (int)strlen(output));
  CHECK(!ferror(stdout) && !ferror(stderr));
  // A short write is completed by another call.
  reset();
  write_chunk = 1;
  CHECK(print_sequence(stdout) == (int)strlen(output));
  CHECK(wrote(1, output));
  // A write that fails part of the way, at every byte.
  for (int space = 0; space < (int)strlen(output); ++space) {
    reset();
    write_space = space;
    CHECK(fprintf(stdout, format, -42, "name", 0x123456789ULL) < 0);
    CHECK(ferror(stdout));
    char engine[sizeof output];
    int engine_size = written_size[1];
    memcpy(engine, written[1], sizeof engine);
    reset();
    write_space = space;
    CHECK(print_sequence(stdout) == -1);
    CHECK(ferror(stdout));
    CHECK(written_size[1] == engine_size &&
          memcmp(written[1], engine, (size_t)engine_size) == 0);
    CHECK(written_size[1] == space);
  }
  // A negative count writes nothing.
  reset();
  CHECK(__udonlibc_print_text(stdout, -1, "x", 1) == -1);
  CHECK(__udonlibc_print_char(stdout, -1, 'x', 3, 0) == -1);
  CHECK(__udonlibc_print_string(stdout, -1, "x", 3, -1, 0) == -1);
  CHECK(__udonlibc_print_int32(stdout, -1, 1, 3, -1,
                               10 << UDONLIBC_PRINT_BASE_SHIFT) == -1);
  CHECK(__udonlibc_print_int64(stdout, -1, 1, 3, -1,
                               10 << UDONLIBC_PRINT_BASE_SHIFT) == -1);
  CHECK(write_calls == 0 && !ferror(stdout));
  // A failing hook.
  reset();
  write_fails = 1;
  CHECK(__udonlibc_print_string(stderr, 0, "x", 0, -1, 0) == -1);
  CHECK(ferror(stderr));
}

static void check_input(void) {
  reset();
  feed("x\xffy", 3);
  CHECK(fgetc(stdin) == 'x');
  // A byte 0xff is 255, not EOF.
  CHECK(getchar() == 0xff);
  CHECK(getc(stdin) == 'y');
  CHECK(!feof(stdin));
  // An empty input (udonlibc_read returns 0) is the end of the file.
  CHECK(fgetc(stdin) == EOF);
  CHECK(feof(stdin) && !ferror(stdin));
  // The end-of-file indicator is sticky (C11 7.21.7.1): new input is read
  // only after clearerr.
  feed("z", 1);
  read_calls = 0;
  CHECK(fgetc(stdin) == EOF);
  CHECK(read_calls == 0);
  clearerr(stdin);
  CHECK(!feof(stdin));
  CHECK(fgetc(stdin) == 'z');

  // A failing read sets the error indicator.
  reset();
  read_fails = 1;
  CHECK(fgetc(stdin) == EOF);
  CHECK(ferror(stdin) && !feof(stdin));
  // Reading stdout reaches the hook with file descriptor 1, which fails.
  reset();
  CHECK(fgetc(stdout) == EOF);
  CHECK(ferror(stdout));
}

static void check_fgets(void) {
  char line[16];
  reset();
  feed("line1\nline2", 11);
  CHECK(fgets(line, sizeof line, stdin) == line);
  CHECK(strcmp(line, "line1\n") == 0);
  CHECK(fgets(line, sizeof line, stdin) == line);
  CHECK(strcmp(line, "line2") == 0);
  CHECK(feof(stdin));
  // At the end of the file with nothing read, fgets returns NULL and leaves
  // the array unchanged.
  clearerr(stdin);
  CHECK(fgets(line, sizeof line, stdin) == NULL);
  CHECK(strcmp(line, "line2") == 0);

  // At most n - 1 characters are read.
  reset();
  feed("abcdef", 6);
  CHECK(fgets(line, 4, stdin) == line);
  CHECK(strcmp(line, "abc") == 0);
  CHECK(fgets(line, 2, stdin) == line);
  CHECK(strcmp(line, "d") == 0);
  // n == 1 stores only the terminator; n <= 0 fails. Neither reads.
  read_calls = 0;
  CHECK(fgets(line, 1, stdin) == line);
  CHECK(line[0] == 0);
  CHECK(fgets(line, 0, stdin) == NULL);
  CHECK(read_calls == 0);
  CHECK(fgets(line, sizeof line, stdin) == line);
  CHECK(strcmp(line, "ef") == 0);

  // A read error returns NULL.
  reset();
  read_fails = 1;
  CHECK(fgets(line, sizeof line, stdin) == NULL);
  CHECK(ferror(stdin));
}

static void check_fread(void) {
  char data[16];
  reset();
  feed("abcdefg", 7);
  memset(data, 0, sizeof data);
  CHECK(fread(data, 2, 3, stdin) == 3);
  CHECK(memcmp(data, "abcdef", 6) == 0);
  CHECK(!feof(stdin));
  // A partial element is not counted.
  CHECK(fread(data, 2, 3, stdin) == 0);
  CHECK(data[0] == 'g');
  CHECK(feof(stdin) && !ferror(stdin));

  reset();
  feed("abc", 3);
  read_calls = 0;
  CHECK(fread(data, 0, 3, stdin) == 0);
  CHECK(fread(data, 3, 0, stdin) == 0);
  CHECK(read_calls == 0);
  CHECK(fread(data, 1, 16, stdin) == 3);
  CHECK(feof(stdin));

  reset();
  read_fails = 1;
  CHECK(fread(data, 1, 4, stdin) == 0);
  CHECK(ferror(stdin) && !feof(stdin));
}

// A user stream (FDEV_SETUP_STREAM, fdevopen): its put appends to `out`,
// its get reads `in` and returns _FDEV_EOF after it, and its flush counts
// its calls. The FILE is the first member, so the functions find the rest.
struct capture {
  FILE file;
  char out[64];
  int out_size;
  const char *in;
  int in_size;
  int puts, gets, flushes;
  // put and get fail with _FDEV_ERR; flush fails with -1.
  int put_fails, get_fails, flush_fails;
};

static int capture_put(char c, FILE *stream) {
  struct capture *capture = (struct capture *)stream;
  ++capture->puts;
  if (capture->put_fails)
    return _FDEV_ERR;
  capture->out[capture->out_size++] = c;
  return (unsigned char)c;
}

static int capture_get(FILE *stream) {
  struct capture *capture = (struct capture *)stream;
  ++capture->gets;
  if (capture->get_fails)
    return _FDEV_ERR;
  if (!capture->in_size)
    return _FDEV_EOF;
  --capture->in_size;
  return (unsigned char)*capture->in++;
}

static int capture_flush(FILE *stream) {
  struct capture *capture = (struct capture *)stream;
  ++capture->flushes;
  return capture->flush_fails ? -1 : 0;
}

static int captured(const struct capture *capture, const char *expected) {
  return capture->out_size == (int)strlen(expected) &&
         memcmp(capture->out, expected, strlen(expected)) == 0;
}

static void check_user_streams(void) {
  reset();
  struct capture capture = {
      .file = FDEV_SETUP_STREAM(capture_put, capture_get, capture_flush,
                                _FDEV_SETUP_RW),
      .in = "ab\ncd",
      .in_size = 5,
  };
  FILE *stream = &capture.file;
  CHECK(_FDEV_SETUP_READ == 0x01 && _FDEV_SETUP_WRITE == 0x02 &&
        _FDEV_SETUP_RW == 0x03 && _FDEV_ERR == -1 && _FDEV_EOF == -2);
  // Every output function calls put once per byte.
  CHECK(fputc(0x141, stream) == 0x41);
  CHECK(putc('b', stream) == 'b');
  CHECK(fputs("cd", stream) == 0);
  CHECK(fwrite("efgh", 2, 2, stream) == 2);
  CHECK(fprintf(stream, "|%d|%s|%c", -42, "xy", 'z') == 9);
  CHECK(forward_fprintf(stream, "%05.1f", 2.5f) == 5);
  CHECK(captured(&capture, "Abcdefgh|-42|xy|z002.5"));
  CHECK(capture.puts == 22 && !ferror(stream));
  // Input calls get once per byte; _FDEV_EOF sets the end-of-file
  // indicator, which is sticky.
  char line[8];
  CHECK(fgetc(stream) == 'a');
  CHECK(fgets(line, sizeof line, stream) == line && strcmp(line, "b\n") == 0);
  CHECK(fread(line, 1, 8, stream) == 2 && line[0] == 'c' && line[1] == 'd');
  CHECK(feof(stream) && !ferror(stream) && capture.gets == 6);
  CHECK(getc(stream) == EOF && capture.gets == 6);
  clearerr(stream);
  CHECK(fgetc(stream) == EOF && feof(stream) && capture.gets == 7);
  // fflush calls flush; a failure returns EOF with the error indicator.
  CHECK(fflush(stream) == 0 && capture.flushes == 1);
  capture.flush_fails = 1;
  CHECK(fflush(stream) == EOF && ferror(stream) && capture.flushes == 2);
  capture.flush_fails = 0;
  clearerr(stream);
  // A failed put or get returns EOF and sets the error indicator.
  capture.put_fails = 1;
  CHECK(fputc('x', stream) == EOF && ferror(stream));
  clearerr(stream);
  CHECK(fprintf(stream, "%d", 123) < 0 && ferror(stream));
  CHECK(fputs("xyz", stream) == EOF);
  capture.put_fails = 0;
  clearerr(stream);
  capture.get_fails = 1;
  CHECK(fgetc(stream) == EOF && ferror(stream) && !feof(stream));
  // The standard streams are untouched: they write through the hooks and
  // fflush(NULL) flushes only them.
  CHECK(printf("%d", 7) == 1 && wrote(1, "7") && capture.puts == 25);
  capture.flushes = 0;
  CHECK(fflush(NULL) == 0 && flush_calls == 2 && capture.flushes == 0);
  CHECK(fclose(stream) == 0 && capture.flushes == 1);

  // A stream open only for writing reads nothing (error indicator), one
  // open only for reading writes nothing, and a null flush succeeds.
  struct capture output = {
      .file = FDEV_SETUP_STREAM(capture_put, NULL, NULL, _FDEV_SETUP_WRITE)};
  CHECK(fgetc(&output.file) == EOF && ferror(&output.file));
  CHECK(fflush(&output.file) == 0);
  struct capture input = {
      .file = FDEV_SETUP_STREAM(NULL, capture_get, NULL, _FDEV_SETUP_READ),
      .in = "q",
      .in_size = 1};
  CHECK(fputc('x', &input.file) == EOF && input.puts == 0);
  CHECK(fprintf(&input.file, "x") == EOF);
  CHECK(fgetc(&input.file) == 'q' && fgetc(&input.file) == EOF);
}

// fdevopen allocates a stream with malloc; fclose flushes and frees it.
static struct capture opened;

static int opened_put(char c, FILE *stream) {
  (void)stream;
  opened.out[opened.out_size++] = c;
  return (unsigned char)c;
}

static int opened_get(FILE *stream) {
  (void)stream;
  return opened.in_size-- > 0 ? (unsigned char)*opened.in++ : _FDEV_EOF;
}

static int opened_flush(FILE *stream) {
  (void)stream;
  ++opened.flushes;
  return 0;
}

static void check_fdevopen(void) {
  reset();
  CHECK(fdevopen(NULL, NULL, opened_flush) == NULL);
  FILE *stream = fdevopen(opened_put, opened_get, opened_flush);
  CHECK(stream != NULL);
  if (!stream)
    return;
  opened.in = "in";
  opened.in_size = 2;
  CHECK(fprintf(stream, "%x", 0xbeef) == 4 && captured(&opened, "beef"));
  CHECK(fgetc(stream) == 'i' && fgetc(stream) == 'n');
  CHECK(fgetc(stream) == EOF && feof(stream));
  CHECK(fclose(stream) == 0 && opened.flushes == 1);
  // Open for writing only, or for reading only.
  stream = fdevopen(opened_put, NULL, NULL);
  CHECK(stream && fgetc(stream) == EOF && fputc('!', stream) == '!');
  CHECK(fclose(stream) == 0 && captured(&opened, "beef!"));
  stream = fdevopen(NULL, opened_get, NULL);
  CHECK(stream && fputc('?', stream) == EOF && captured(&opened, "beef!"));
  CHECK(fclose(stream) == 0);
  CHECK(write_calls == 0);
}

int udonlibc_stdio_tests(udonlibc_test_failure *failure) {
  report = failure;
  check_streams();
  check_layout();
  check_output();
  check_short_writes();
  check_write_errors();
  check_printf();
  check_print_primitives();
  check_input();
  check_fgets();
  check_fread();
  check_user_streams();
  check_fdevopen();
  reset();
  return failures;
}
