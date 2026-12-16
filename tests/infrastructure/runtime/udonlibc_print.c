// Behavior of the string output primitives of the constant-format printf
// expansion (libraries/udonlibc/src/stdio/print.h): every conversion they
// cover is compared byte for byte, with its result, with Picolibc's
// vfprintf through snprintf of the same format. The conversions take their
// width and precision from `*` arguments, so one format covers every
// width, including negative ones, and the absence of a precision (-1).
// Each comparison runs with several buffer sizes, so the stores that the
// primitives drop past n - 1 bytes and the terminator are checked too. The
// stream primitives are checked in udonlibc_stdio.c, which defines the
// stdio hooks.

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../../libraries/udonlibc/src/stdio/print.h"
#include "udonlibc_test.h"

enum { BUFFER = 96 };

static char expected[BUFFER];
// The whole output, whose length picks the buffer sizes.
static char scratch[BUFFER];
static char actual[BUFFER];

// The buffer sizes of each comparison: everything, a part, one byte (only
// the terminator) and none.
static size_t sizes(int length, size_t index) {
  switch (index) {
  case 0:
    return BUFFER;
  case 1:
    return (size_t)length / 2 + 1;
  case 2:
    return 1;
  default:
    return 0;
  }
}

// Compares the buffer and the result of one primitive sequence with
// snprintf's. The buffers start filled with '#', so a byte stored past the
// terminator differs.
static void compare(int line, const char *format, int expected_result,
                    int actual_result) {
  if (expected_result == actual_result && memcmp(expected, actual, BUFFER) == 0)
    return;
  ++failures;
  char message[3 * BUFFER];
  snprintf(message, sizeof message, "%s: %d \"%.40s\", expected %d \"%.40s\"",
           format, actual_result, actual, expected_result, expected);
  report(__FILE_NAME__, line, message);
}

static void clear(void) {
  memset(expected, '#', BUFFER);
  memset(actual, '#', BUFFER);
}

// The printf flags of `flags` (UDONLIBC_PRINT_LEFT, ...) as format text.
static void flag_text(char *text, int flags) {
  if (flags & UDONLIBC_PRINT_LEFT)
    *text++ = '-';
  if (flags & UDONLIBC_PRINT_PLUS)
    *text++ = '+';
  if (flags & UDONLIBC_PRINT_SPACE)
    *text++ = ' ';
  if (flags & UDONLIBC_PRINT_ALT)
    *text++ = '#';
  if (flags & UDONLIBC_PRINT_ZERO)
    *text++ = '0';
  *text = 0;
}

static const int widths[] = {-12, -3, -1, 0, 1, 3, 12, 30};
static const int precisions[] = {-5, -1, 0, 1, 3, 12};

// The integer conversions and their flags.
static const struct {
  char conversion;
  int flags;
} conversions[] = {
    {'d', UDONLIBC_PRINT_SIGNED | 10 << UDONLIBC_PRINT_BASE_SHIFT},
    {'i', UDONLIBC_PRINT_SIGNED | 10 << UDONLIBC_PRINT_BASE_SHIFT},
    {'u', 10 << UDONLIBC_PRINT_BASE_SHIFT},
    {'o', 8 << UDONLIBC_PRINT_BASE_SHIFT},
    {'x', 16 << UDONLIBC_PRINT_BASE_SHIFT},
    {'X', UDONLIBC_PRINT_UPPER | 16 << UDONLIBC_PRINT_BASE_SHIFT},
};

static const int32_t values32[] = {0,  1,      -1,      7,      -7,
                                   42, 0x1234, INT_MAX, INT_MIN};
static const int64_t values64[] = {0,
                                   1,
                                   -1,
                                   255,
                                   -123456789012345LL,
                                   0x123456789abcdefLL,
                                   LLONG_MAX,
                                   LLONG_MIN,
                                   4294967296LL};

// Every flag set, width, precision and buffer size of every 32-bit and
// 64-bit integer conversion.
static void check_integers(void) {
  for (size_t c = 0; c < sizeof conversions / sizeof conversions[0]; ++c)
    for (int flags = 0; flags < 32; ++flags)
      for (size_t w = 0; w < sizeof widths / sizeof widths[0]; ++w)
        for (size_t p = 0; p < sizeof precisions / sizeof precisions[0]; ++p) {
          // %<flags>*.*<conversion> and %<flags>*.*ll<conversion>.
          char format[16] = "%";
          flag_text(format + 1, flags);
          char format64[16];
          strcpy(format64, format);
          strcat(format, "*.*");
          strcat(format64, "*.*ll");
          size_t at = strlen(format), at64 = strlen(format64);
          format[at] = format64[at64] = conversions[c].conversion;
          format[at + 1] = format64[at64 + 1] = 0;
          int all = flags | conversions[c].flags;
          int width = widths[w];
          int precision = precisions[p];
          for (size_t v = 0; v < sizeof values32 / sizeof values32[0]; ++v)
            for (size_t i = 0; i < 4; ++i) {
              clear();
              int length = snprintf(scratch, BUFFER, format, width, precision,
                                    values32[v]);
              size_t n = sizes(length, i);
              int want =
                  snprintf(expected, n, format, width, precision, values32[v]);
              int got = __udonlibc_string_print_end(
                  actual, n,
                  __udonlibc_string_print_int32(actual, n, 0,
                                                (uint32_t)values32[v], width,
                                                precision, all));
              compare(__LINE__, format, want, got);
            }
          for (size_t v = 0; v < sizeof values64 / sizeof values64[0]; ++v)
            for (size_t i = 0; i < 4; ++i) {
              clear();
              int length = snprintf(scratch, BUFFER, format64, width, precision,
                                    values64[v]);
              size_t n = sizes(length, i);
              int want = snprintf(expected, n, format64, width, precision,
                                  values64[v]);
              int got = __udonlibc_string_print_end(
                  actual, n,
                  __udonlibc_string_print_int64(actual, n, 0,
                                                (uint64_t)values64[v], width,
                                                precision, all));
              compare(__LINE__, format64, want, got);
            }
        }
}

// %c and %s: only '-' changes them (the 0 flag still pads with spaces); %c
// ignores its precision.
static void check_characters(void) {
  static const char *const strings[] = {"", "a", "hello", "hello world", 0};
  for (int flags = 0; flags < 32; ++flags)
    for (size_t w = 0; w < sizeof widths / sizeof widths[0]; ++w)
      for (size_t p = 0; p < sizeof precisions / sizeof precisions[0]; ++p) {
        char format[16] = "%";
        flag_text(format + 1, flags);
        size_t at = strlen(format);
        memcpy(format + at, "*.*s", 5);
        for (size_t s = 0; s < sizeof strings / sizeof strings[0]; ++s)
          for (size_t i = 0; i < 4; ++i) {
            clear();
            int length = snprintf(scratch, BUFFER, format, widths[w],
                                  precisions[p], strings[s]);
            size_t n = sizes(length, i);
            int want = snprintf(expected, n, format, widths[w], precisions[p],
                                strings[s]);
            int got = __udonlibc_string_print_end(
                actual, n,
                __udonlibc_string_print_string(
                    actual, n, 0, strings[s], widths[w], precisions[p], flags));
            compare(__LINE__, format, want, got);
          }
        format[at + 3] = 'c';
        static const int characters[] = {'x', 0, 0x1e9, -1};
        for (size_t k = 0; k < sizeof characters / sizeof characters[0]; ++k)
          for (size_t i = 0; i < 4; ++i) {
            clear();
            int length = snprintf(scratch, BUFFER, format, widths[w],
                                  precisions[p], characters[k]);
            size_t n = sizes(length, i);
            int want = snprintf(expected, n, format, widths[w], precisions[p],
                                characters[k]);
            int got = __udonlibc_string_print_end(
                actual, n,
                __udonlibc_string_print_char(actual, n, 0, characters[k],
                                             widths[w], flags));
            compare(__LINE__, format, want, got);
          }
      }
}

// A sequence of primitives threads the count: each stores its bytes after
// the previous ones, and the stores stop at n - 1 bytes wherever that
// falls, inside text, padding, a prefix or digits.
static void check_sequences(void) {
  const char *format = "ab%-6s|%#08x|%+.3d%c%%";
  for (size_t n = 0; n < 40; ++n) {
    clear();
    int want = snprintf(expected, n, format, "xy", 0xbeefu, 5, 'z');
    int count = __udonlibc_string_print_text(actual, n, 0, "ab", 2);
    count = __udonlibc_string_print_string(actual, n, count, "xy", 6, -1,
                                           UDONLIBC_PRINT_LEFT);
    count = __udonlibc_string_print_char(actual, n, count, '|', 0, 0);
    count =
        __udonlibc_string_print_int32(actual, n, count, 0xbeefu, 8, -1,
                                      UDONLIBC_PRINT_ALT | UDONLIBC_PRINT_ZERO |
                                          16 << UDONLIBC_PRINT_BASE_SHIFT);
    count = __udonlibc_string_print_text(actual, n, count, "|", 1);
    count = __udonlibc_string_print_int32(actual, n, count, 5, 0, 3,
                                          UDONLIBC_PRINT_PLUS |
                                              UDONLIBC_PRINT_SIGNED |
                                              10 << UDONLIBC_PRINT_BASE_SHIFT);
    count = __udonlibc_string_print_char(actual, n, count, 'z', 0, 0);
    count = __udonlibc_string_print_text(actual, n, count, "%", 1);
    compare(__LINE__, format, want,
            __udonlibc_string_print_end(actual, n, count));
  }
  // sprintf has no bound.
  clear();
  int want = sprintf(expected, "%5d", -42);
  int got = __udonlibc_string_print_end(
      actual, SIZE_MAX,
      __udonlibc_string_print_int32(actual, SIZE_MAX, 0, (uint32_t)-42, 5, -1,
                                    UDONLIBC_PRINT_SIGNED |
                                        10 << UDONLIBC_PRINT_BASE_SHIFT));
  compare(__LINE__, "%5d", want, got);
  // An empty output stores only the terminator.
  clear();
  want = snprintf(expected, BUFFER, "");
  got = __udonlibc_string_print_end(actual, BUFFER, 0);
  compare(__LINE__, "", want, got);
}

int udonlibc_print_tests(udonlibc_test_failure *failure) {
  report = failure;
  check_integers();
  check_characters();
  check_sequences();
  return failures;
}
