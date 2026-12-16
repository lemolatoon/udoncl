// Behavior of the UdonLibC stdio buffer backend (UdonLibC::stdio_buffer)
// through <stdio.h> and its exports. tests/infrastructure/udonlibc_native.py
// builds the backend and this test with UDONLIBC_STDIO_BUFFER_BYTES=8.

#include <stdio.h>
#include <string.h>
#include <udoncl/array.h>

#include "udonlibc_test.h"

#if UDONLIBC_STDIO_BUFFER_BYTES != 8
#error "the stdio buffer test expects UDONLIBC_STDIO_BUFFER_BYTES=8"
#endif

int udonlibc_stdio_drain(int fd, udon_int32_array_t bytes);
int udonlibc_stdio_pending(int fd);
int udonlibc_stdio_feed(udon_int32_array_t bytes, int count);

static int32_t elements[16];
static udon_int32_array_native_t array = {elements, 16};

// Drains `fd` into an array of `length` elements and compares the drained
// bytes with the NUL-terminated `expected`.
static int drained(int fd, int length, const char *expected) {
  memset(elements, 0x55, sizeof elements);
  array.length = length;
  int count = udonlibc_stdio_drain(fd, &array);
  if (count != (int)strlen(expected))
    return 0;
  for (int index = 0; index < count; ++index)
    if (elements[index] != (unsigned char)expected[index])
      return 0;
  // Elements after the drained bytes are not written.
  return count == length || elements[count] == 0x55555555;
}

// Feeds the first `count` elements of the NUL-terminated `text` to stdin
// through an array of strlen(text) elements.
static int feed(const char *text, int count) {
  array.length = (int)strlen(text);
  for (int index = 0; index < array.length; ++index)
    elements[index] = (unsigned char)text[index];
  return udonlibc_stdio_feed(&array, count);
}

static void check_output(void) {
  CHECK(udonlibc_stdio_pending(1) == 0 && udonlibc_stdio_pending(2) == 0);
  CHECK(puts("abc") >= 0);
  CHECK(fputs("e", stderr) >= 0);
  CHECK(udonlibc_stdio_pending(1) == 4);
  CHECK(udonlibc_stdio_pending(2) == 1);
  // Bytes are drained in order, as many as the array holds.
  CHECK(drained(1, 2, "ab"));
  CHECK(udonlibc_stdio_pending(1) == 2);
  CHECK(drained(1, 16, "c\n"));
  CHECK(drained(1, 16, ""));
  CHECK(drained(2, 16, "e"));
  // The backend writes every byte at once and defines no udonlibc_flush:
  // the default of the library flushes nothing.
  CHECK(fputs("ab", stdout) >= 0);
  CHECK(fflush(stdout) == 0 && fflush(NULL) == 0);
  CHECK(!ferror(stdout));
  CHECK(drained(1, 16, "ab"));
  // A byte is an element from 0 to 255.
  CHECK(putchar(0xe3) == 0xe3);
  CHECK(drained(1, 16, "\xe3"));
  // stdin has no output; other file descriptors do not exist.
  array.length = 16;
  CHECK(udonlibc_stdio_drain(0, &array) == -1);
  CHECK(udonlibc_stdio_drain(3, &array) == -1);
  CHECK(udonlibc_stdio_pending(3) == -1);
  CHECK(udonlibc_stdio_pending(-1) == -1);
}

static void check_output_overflow(void) {
  // A full buffer accepts no more bytes: the write is short, the newest
  // bytes are dropped and the stream's error indicator is set. The bytes
  // already in the buffer are kept.
  CHECK(fwrite("0123456789", 1, 10, stdout) == 8);
  CHECK(ferror(stdout));
  CHECK(udonlibc_stdio_pending(1) == 8);
  CHECK(puts("x") == EOF);
  clearerr(stdout);
  // The buffer wraps around.
  CHECK(drained(1, 5, "01234"));
  CHECK(fputs("abcdef", stdout) == EOF);
  CHECK(ferror(stdout));
  clearerr(stdout);
  CHECK(drained(1, 16, "567abcde"));
  CHECK(fputs("ABCDEFG", stdout) >= 0);
  CHECK(drained(1, 16, "ABCDEFG"));
  CHECK(!ferror(stdout));
  // stdout and stderr have their own buffers.
  CHECK(fputs("12345678", stdout) >= 0);
  CHECK(fputs("abcdefgh", stderr) >= 0);
  CHECK(drained(2, 16, "abcdefgh"));
  CHECK(drained(1, 16, "12345678"));
}

static void check_input(void) {
  char line[16];
  CHECK(udonlibc_stdio_pending(0) == 0);
  // An empty stdin is the end of the file.
  CHECK(getchar() == EOF);
  CHECK(feof(stdin));
  clearerr(stdin);
  CHECK(feed("hi\nyou", 6) == 6);
  CHECK(udonlibc_stdio_pending(0) == 6);
  CHECK(fgets(line, sizeof line, stdin) == line);
  CHECK(strcmp(line, "hi\n") == 0);
  CHECK(udonlibc_stdio_pending(0) == 3);
  CHECK(fgets(line, sizeof line, stdin) == line);
  CHECK(strcmp(line, "you") == 0);
  CHECK(feof(stdin));
  clearerr(stdin);

  // Only the first `count` elements are fed, and only their low 8 bits.
  array.length = 3;
  elements[0] = 0x141;
  elements[1] = 'b';
  elements[2] = 'c';
  CHECK(udonlibc_stdio_feed(&array, 2) == 2);
  CHECK(getchar() == 'A');
  CHECK(getchar() == 'b');
  CHECK(getchar() == EOF);
  clearerr(stdin);
  // A count beyond the array is limited to its length; a negative count
  // feeds nothing.
  CHECK(feed("xy", 5) == 2);
  CHECK(feed("xy", -1) == 0);
  CHECK(udonlibc_stdio_pending(0) == 2);
  CHECK(fread(line, 1, 2, stdin) == 2);
  CHECK(memcmp(line, "xy", 2) == 0);

  // A full stdin accepts only what fits; the input already fed is kept.
  CHECK(feed("0123456789", 10) == 8);
  CHECK(feed("z", 1) == 0);
  CHECK(fread(line, 1, 3, stdin) == 3);
  CHECK(memcmp(line, "012", 3) == 0);
  // The buffer wraps around.
  CHECK(feed("abcd", 4) == 3);
  CHECK(udonlibc_stdio_pending(0) == 8);
  memset(line, 0, sizeof line);
  CHECK(fread(line, 1, 16, stdin) == 8);
  CHECK(memcmp(line, "34567abc", 8) == 0);
  CHECK(feof(stdin));
  clearerr(stdin);

  // stdout and stderr have no input.
  CHECK(fgetc(stdout) == EOF);
  CHECK(ferror(stdout));
  clearerr(stdout);
}

int udonlibc_stdio_buffer_tests(udonlibc_test_failure *failure) {
  report = failure;
  check_output();
  check_output_overflow();
  check_input();
  return failures;
}
