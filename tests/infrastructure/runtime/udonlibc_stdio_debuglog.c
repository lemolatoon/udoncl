// Behavior of the UdonLibC Debug.Log backend (UdonLibC::stdio_debuglog)
// through <stdio.h>. tests/infrastructure/udonlibc_native.py builds the backend
// and this test with UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES=8.
//
// A native build has neither managed strings nor a Unity console, so this
// file defines udonStringFromUtf16, udonDebugLog, udonDebugLogWarning and
// udonDebugLogError (<udoncl/debug.h> only declares them natively): they
// record each message with its UTF-16 code units.

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <udoncl/debug.h>

#include "udonlibc_test.h"

#if UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES != 8
#error "the stdio Debug.Log test expects UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES=8"
#endif

enum {
  max_messages = 16,
  max_units = 16,
  log_info = 0,
  log_warning = 1,
  log_error = 2,
};

static struct {
  int level;
  int count;
  uint16_t units[max_units];
} messages[max_messages];
static int message_count;
// A message that did not fit in the record.
static int overflowed;

// The descriptors udonStringFromUtf16 returns. Each refers to the caller's
// units, which the backend keeps unchanged until it logged the message.
static udon_string_native_t strings[4];
static int next_string;

udon_string_t udonStringFromUtf16(const uint16_t *units, int32_t count) {
  udon_string_native_t *string = &strings[next_string++ & 3];
  string->data = units;
  string->length = count;
  return string;
}

static void record(int level, udon_string_t message) {
  if (message_count == max_messages || message->length > max_units) {
    overflowed = 1;
    return;
  }
  messages[message_count].level = level;
  messages[message_count].count = message->length;
  memcpy(messages[message_count].units, message->data,
         (size_t)message->length * sizeof(uint16_t));
  ++message_count;
}

void udonDebugLog(udon_string_t message) { record(log_info, message); }
void udonDebugLogWarning(udon_string_t message) {
  record(log_warning, message);
}
void udonDebugLogError(udon_string_t message) { record(log_error, message); }

static void reset(void) {
  message_count = 0;
  overflowed = 0;
  clearerr(stdin);
  clearerr(stdout);
  clearerr(stderr);
}

// Whether message `index` was logged at `level` with the code units of the
// NUL-terminated UTF-16 `expected`.
static int logged(int index, int level, const uint16_t *expected) {
  int count = 0;
  while (expected[count])
    ++count;
  return !overflowed && index < message_count &&
         messages[index].level == level && messages[index].count == count &&
         memcmp(messages[index].units, expected,
                (size_t)count * sizeof(uint16_t)) == 0;
}

static void check_lines(void) {
  reset();
  // A newline logs the line without the newline: stdout with Debug.Log,
  // stderr with Debug.LogError.
  CHECK(puts("hi") >= 0);
  CHECK(message_count == 1 && logged(0, log_info, u"hi"));
  CHECK(fputs("err\n", stderr) >= 0);
  CHECK(message_count == 2 && logged(1, log_error, u"err"));
  // An empty line is an empty message.
  CHECK(puts("") >= 0);
  CHECK(message_count == 3 && logged(2, log_info, u""));
  // Several lines in one write are several messages.
  CHECK(fputs("a\nb\n\nc", stdout) >= 0);
  CHECK(message_count == 6 && logged(3, log_info, u"a") &&
        logged(4, log_info, u"b") && logged(5, log_info, u""));
  CHECK(fflush(stdout) == 0);
  CHECK(message_count == 7 && logged(6, log_info, u"c"));
  CHECK(!ferror(stdout) && !ferror(stderr));
  // stdout and stderr have their own lines.
  reset();
  CHECK(fputs("o", stdout) >= 0);
  CHECK(fputs("e\n", stderr) >= 0);
  CHECK(fputs("ut\n", stdout) >= 0);
  CHECK(message_count == 2 && logged(0, log_error, u"e") &&
        logged(1, log_info, u"out"));
  // A partial line is logged by fflush. fflush of an empty line logs
  // nothing.
  CHECK(fflush(stdout) == 0);
  CHECK(message_count == 2);
  CHECK(fputs("ab", stdout) >= 0);
  CHECK(putchar('c') == 'c');
  CHECK(message_count == 2);
  CHECK(fflush(stdout) == 0);
  CHECK(message_count == 3 && logged(2, log_info, u"abc"));
  CHECK(fflush(stdout) == 0);
  CHECK(message_count == 3);
  // fflush(NULL) logs the partial lines of stdout, then stderr.
  CHECK(fputs("2", stderr) >= 0);
  CHECK(fputs("1", stdout) >= 0);
  CHECK(fflush(NULL) == 0);
  CHECK(message_count == 5 && logged(3, log_info, u"1") &&
        logged(4, log_error, u"2"));
}

static void check_long_lines(void) {
  reset();
  // A line of more than UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES bytes is logged in
  // pieces of that many bytes.
  CHECK(puts("0123456789abcdefghij") >= 0);
  CHECK(message_count == 3 && logged(0, log_info, u"01234567") &&
        logged(1, log_info, u"89abcdef") && logged(2, log_info, u"ghij"));
  // A full line is logged only when another byte follows, so a line of
  // exactly that many bytes is one message.
  CHECK(fputs("ABCDEFGH\n", stderr) >= 0);
  CHECK(message_count == 4 && logged(3, log_error, u"ABCDEFGH"));
  CHECK(fputs("ABCDEFGH", stdout) >= 0);
  CHECK(message_count == 4);
  CHECK(fflush(stdout) == 0);
  CHECK(message_count == 5 && logged(4, log_info, u"ABCDEFGH"));
}

static void check_utf8(void) {
  reset();
  // UTF-8 becomes UTF-16: two-, three- and four-byte sequences, the last a
  // surrogate pair.
  CHECK(puts("\xc3\xa9\xe3\x81\x82") >= 0);
  CHECK(puts("\xf0\x9f\x98\x80!") >= 0);
  CHECK(message_count == 2 && logged(0, log_info, u"\u00e9\u3042") &&
        logged(1, log_info, u"\U0001f600!"));
  // A sequence is never split between pieces: a full line keeps the
  // beginning of an incomplete sequence for the next piece.
  reset();
  CHECK(puts("\xc3\xa9\xe3\x81\x82\xf0\x9f\x98\x80") >= 0);
  CHECK(message_count == 2 && logged(0, log_info, u"\u00e9\u3042") &&
        logged(1, log_info, u"\U0001f600"));
  reset();
  CHECK(puts("abcdef\xe3\x81\x82xyz") >= 0);
  CHECK(message_count == 2 && logged(0, log_info, u"abcdef") &&
        logged(1, log_info, u"\u3042xyz"));
}

static void check_invalid_utf8(void) {
  reset();
  // Invalid UTF-8 becomes U+FFFD, one per maximal subpart: a byte that
  // starts no sequence, a lone continuation byte, an overlong form (E0 80),
  // an encoded surrogate (ED A0 80) and a value above U+10FFFF (F4 90).
  CHECK(puts("\xff") >= 0);
  CHECK(puts("a\x80"
             "b") >= 0);
  CHECK(puts("\xe0\x80") >= 0);
  CHECK(puts("\xed\xa0\x80") >= 0);
  CHECK(puts("\xf4\x90") >= 0);
  CHECK(message_count == 5 && logged(0, log_info, u"\ufffd") &&
        logged(1, log_info,
               u"a\ufffd"
               "b") &&
        logged(2, log_info, u"\ufffd\ufffd") &&
        logged(3, log_info, u"\ufffd\ufffd\ufffd") &&
        logged(4, log_info, u"\ufffd\ufffd"));
  // A sequence cut off by the end of the line or by fflush is one U+FFFD,
  // and the byte that interrupts a sequence starts the next one.
  reset();
  CHECK(puts("\xe3\x81") >= 0);
  CHECK(fputs("x\xf0\x9f", stderr) >= 0);
  CHECK(fflush(stderr) == 0);
  CHECK(puts("\xe3"
             "a\xc3\xa9") >= 0);
  CHECK(message_count == 3 && logged(0, log_info, u"\ufffd") &&
        logged(1, log_error, u"x\ufffd") &&
        logged(2, log_info,
               u"\ufffd"
               "a\u00e9"));
}

static void check_input(void) {
  reset();
  // stdin has no input: every read is the end of the file.
  CHECK(getchar() == EOF);
  CHECK(feof(stdin) && !ferror(stdin));
  clearerr(stdin);
  char line[4];
  CHECK(fgets(line, sizeof line, stdin) == NULL);
  // stdin has no output, and stdout and stderr no input.
  CHECK(fputc('a', stdin) == EOF && ferror(stdin));
  CHECK(fgetc(stdout) == EOF && ferror(stdout));
  CHECK(message_count == 0);
}

int udonlibc_stdio_debuglog_tests(udonlibc_test_failure *failure) {
  report = failure;
  check_lines();
  check_long_lines();
  check_utf8();
  check_invalid_utf8();
  check_input();
  return failures;
}
