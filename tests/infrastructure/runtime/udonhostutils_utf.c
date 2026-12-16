// Behavior of the UdonHostUtils UTF helpers (<udonhost/utf.h>), compiled
// natively by tests/infrastructure/udonhostutils_native.py.

#include <string.h>
#include <udonhost/utf.h>

#include "udonhostutils_test.h"

// Decodes the first `length` bytes of `bytes` and checks the result and the
// code point.
static int utf8_decodes(const char *bytes, int32_t length, int32_t result,
                        int32_t code_point) {
  int32_t decoded = -2;
  return udonUtf8Decode(bytes, length, &decoded) == result &&
         decoded == code_point;
}

// Encodes `code_point` with enough capacity and checks the result and the
// NUL-terminated `expected` bytes.
static int utf8_encodes(int32_t code_point, int32_t result,
                        const char *expected) {
  char bytes[8];
  memset(bytes, 0x55, sizeof bytes);
  int32_t length = result < 0 ? -result : result;
  return udonUtf8Encode(code_point, bytes, (int32_t)sizeof bytes) == result &&
         (int32_t)strlen(expected) == length &&
         memcmp(bytes, expected, (size_t)length) == 0 && bytes[length] == 0x55;
}

static int utf16_decodes(const uint16_t *units, int32_t length, int32_t result,
                         int32_t code_point) {
  int32_t decoded = -2;
  return udonUtf16Decode(units, length, &decoded) == result &&
         decoded == code_point;
}

static int utf16_encodes(int32_t code_point, int32_t result, uint16_t first,
                         uint16_t second) {
  uint16_t units[3] = {0x5555, 0x5555, 0x5555};
  int32_t length = result < 0 ? -result : result;
  return udonUtf16Encode(code_point, units, 3) == result && units[0] == first &&
         (length == 1 || units[1] == second) && units[length] == 0x5555;
}

static void check_utf8_decode(void) {
  CHECK(utf8_decodes("A", 1, 1, 0x41));
  CHECK(utf8_decodes("", 1, 1, 0));
  CHECK(utf8_decodes("\x7f", 1, 1, 0x7f));
  CHECK(utf8_decodes("\xc2\x80", 2, 2, 0x80));
  CHECK(utf8_decodes("\xc3\xa9", 2, 2, 0xe9));
  CHECK(utf8_decodes("\xdf\xbf", 2, 2, 0x7ff));
  CHECK(utf8_decodes("\xe0\xa0\x80", 3, 3, 0x800));
  CHECK(utf8_decodes("\xe2\x82\xac", 3, 3, 0x20ac));
  CHECK(utf8_decodes("\xed\x9f\xbf", 3, 3, 0xd7ff));
  CHECK(utf8_decodes("\xee\x80\x80", 3, 3, 0xe000));
  CHECK(utf8_decodes("\xef\xbf\xbd", 3, 3, 0xfffd));
  CHECK(utf8_decodes("\xef\xbf\xbf", 3, 3, 0xffff));
  CHECK(utf8_decodes("\xf0\x90\x80\x80", 4, 4, 0x10000));
  CHECK(utf8_decodes("\xf0\x9f\x98\x80", 4, 4, 0x1f600));
  // The maximum code point.
  CHECK(utf8_decodes("\xf4\x8f\xbf\xbf", 4, 4, 0x10ffff));
  // Only the first code point is decoded.
  CHECK(utf8_decodes("\xc3\xa9Z", 3, 2, 0xe9));
  // Empty input consumes nothing and stores nothing.
  CHECK(utf8_decodes("A", 0, 0, -2));
  CHECK(utf8_decodes("A", -1, 0, -2));
  // Above U+10FFFF: F4 90 is never a prefix of a scalar value.
  CHECK(utf8_decodes("\xf4\x90\x80\x80", 4, -1, 0xfffd));
  CHECK(utf8_decodes("\xf5\x80\x80\x80", 4, -1, 0xfffd));
  CHECK(utf8_decodes("\xff", 1, -1, 0xfffd));
  // Overlong forms are replaced byte by byte.
  CHECK(utf8_decodes("\xc0\x80", 2, -1, 0xfffd));
  CHECK(utf8_decodes("\xc1\xbf", 2, -1, 0xfffd));
  CHECK(utf8_decodes("\xe0\x80\x80", 3, -1, 0xfffd));
  CHECK(utf8_decodes("\xe0\x9f\xbf", 3, -1, 0xfffd));
  CHECK(utf8_decodes("\xf0\x80\x80\x80", 4, -1, 0xfffd));
  CHECK(utf8_decodes("\xf0\x8f\xbf\xbf", 4, -1, 0xfffd));
  // Encoded surrogates.
  CHECK(utf8_decodes("\xed\xa0\x80", 3, -1, 0xfffd));
  CHECK(utf8_decodes("\xed\xbf\xbf", 3, -1, 0xfffd));
  // A continuation byte without a lead byte.
  CHECK(utf8_decodes("\x80", 1, -1, 0xfffd));
  CHECK(utf8_decodes("\xbf\x80", 2, -1, 0xfffd));
  // Truncated sequences are one maximal subpart.
  CHECK(utf8_decodes("\xc3", 1, -1, 0xfffd));
  CHECK(utf8_decodes("\xe2\x82", 2, -2, 0xfffd));
  CHECK(utf8_decodes("\xf0\x9f\x98", 3, -3, 0xfffd));
  CHECK(utf8_decodes("\xe2\x82\xac", 2, -2, 0xfffd));
  CHECK(utf8_decodes("\xe2\x82Z", 3, -2, 0xfffd));
  CHECK(utf8_decodes("\xf4\x8f\xbf\x41", 4, -3, 0xfffd));
  CHECK(utf8_decodes("\xc3Z", 2, -1, 0xfffd));
}

static void check_utf8_encode(void) {
  CHECK(utf8_encodes(0x41, 1, "A"));
  CHECK(utf8_encodes(0x7f, 1, "\x7f"));
  CHECK(utf8_encodes(0x80, 2, "\xc2\x80"));
  CHECK(utf8_encodes(0x7ff, 2, "\xdf\xbf"));
  CHECK(utf8_encodes(0x800, 3, "\xe0\xa0\x80"));
  CHECK(utf8_encodes(0x20ac, 3, "\xe2\x82\xac"));
  CHECK(utf8_encodes(0xd7ff, 3, "\xed\x9f\xbf"));
  CHECK(utf8_encodes(0xe000, 3, "\xee\x80\x80"));
  CHECK(utf8_encodes(0xffff, 3, "\xef\xbf\xbf"));
  CHECK(utf8_encodes(0x10000, 4, "\xf0\x90\x80\x80"));
  CHECK(utf8_encodes(0x1f600, 4, "\xf0\x9f\x98\x80"));
  CHECK(utf8_encodes(0x10ffff, 4, "\xf4\x8f\xbf\xbf"));
  // U+0000 is one zero byte.
  char zero[2] = {0x55, 0x55};
  CHECK(udonUtf8Encode(0, zero, 2) == 1 && zero[0] == 0 && zero[1] == 0x55);
  // Values that are not scalar values encode U+FFFD.
  CHECK(utf8_encodes(0xd800, -3, "\xef\xbf\xbd"));
  CHECK(utf8_encodes(0xdfff, -3, "\xef\xbf\xbd"));
  CHECK(utf8_encodes(0x110000, -3, "\xef\xbf\xbd"));
  CHECK(utf8_encodes(-1, -3, "\xef\xbf\xbd"));
  CHECK(utf8_encodes(INT32_MAX, -3, "\xef\xbf\xbd"));
  CHECK(utf8_encodes(INT32_MIN, -3, "\xef\xbf\xbd"));
  // A destination that is too small is not written.
  char bytes[4] = {0x55, 0x55, 0x55, 0x55};
  CHECK(udonUtf8Encode(0x20ac, bytes, 2) == 3);
  CHECK(udonUtf8Encode(0x1f600, bytes, 3) == 4);
  CHECK(udonUtf8Encode(0x41, bytes, 0) == 1);
  CHECK(udonUtf8Encode(0xd800, bytes, 2) == -3);
  CHECK(bytes[0] == 0x55 && bytes[1] == 0x55 && bytes[2] == 0x55);
  // Measuring needs no destination.
  CHECK(udonUtf8Encode(0x1f600, 0, 0) == 4);
}

static void check_utf16_decode(void) {
  static const uint16_t a[] = {0x41};
  static const uint16_t bmp[] = {0xffff};
  static const uint16_t e000[] = {0xe000};
  static const uint16_t pair[] = {0xd83d, 0xde00, 0x41};
  static const uint16_t first[] = {0xd800, 0xdc00};
  static const uint16_t max[] = {0xdbff, 0xdfff};
  static const uint16_t high_ascii[] = {0xd83d, 0x41};
  static const uint16_t high_high[] = {0xd800, 0xd800};
  static const uint16_t low[] = {0xdc00, 0xd800};
  static const uint16_t low_end[] = {0xdfff};
  CHECK(utf16_decodes(a, 1, 1, 0x41));
  CHECK(utf16_decodes(bmp, 1, 1, 0xffff));
  CHECK(utf16_decodes(e000, 1, 1, 0xe000));
  CHECK(utf16_decodes(pair, 3, 2, 0x1f600));
  CHECK(utf16_decodes(first, 2, 2, 0x10000));
  CHECK(utf16_decodes(max, 2, 2, 0x10ffff));
  CHECK(utf16_decodes(a, 0, 0, -2));
  CHECK(utf16_decodes(a, -5, 0, -2));
  // Unpaired surrogates: a high surrogate at the end, a high surrogate
  // before a unit that is not a low surrogate, and a low surrogate.
  CHECK(utf16_decodes(pair, 1, -1, 0xfffd));
  CHECK(utf16_decodes(high_ascii, 2, -1, 0xfffd));
  CHECK(utf16_decodes(high_high, 2, -1, 0xfffd));
  CHECK(utf16_decodes(low, 2, -1, 0xfffd));
  CHECK(utf16_decodes(low_end, 1, -1, 0xfffd));
}

static void check_utf16_encode(void) {
  CHECK(utf16_encodes(0, 1, 0, 0));
  CHECK(utf16_encodes(0x41, 1, 0x41, 0));
  CHECK(utf16_encodes(0xd7ff, 1, 0xd7ff, 0));
  CHECK(utf16_encodes(0xe000, 1, 0xe000, 0));
  CHECK(utf16_encodes(0xffff, 1, 0xffff, 0));
  CHECK(utf16_encodes(0x10000, 2, 0xd800, 0xdc00));
  CHECK(utf16_encodes(0x1f600, 2, 0xd83d, 0xde00));
  CHECK(utf16_encodes(0x10ffff, 2, 0xdbff, 0xdfff));
  CHECK(utf16_encodes(0xd800, -1, 0xfffd, 0));
  CHECK(utf16_encodes(0xdc00, -1, 0xfffd, 0));
  CHECK(utf16_encodes(0x110000, -1, 0xfffd, 0));
  CHECK(utf16_encodes(-1, -1, 0xfffd, 0));
  uint16_t units[2] = {0x5555, 0x5555};
  CHECK(udonUtf16Encode(0x1f600, units, 1) == 2);
  CHECK(udonUtf16Encode(0x41, units, 0) == 1);
  CHECK(udonUtf16Encode(0xdc00, units, 0) == -1);
  CHECK(units[0] == 0x5555 && units[1] == 0x5555);
  CHECK(udonUtf16Encode(0x10ffff, 0, 0) == 2);
}

// "aé€\U0001F600": one code point of every UTF-8 length.
static const char text8[] = "a\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80";
static const uint16_t text16[] = {0x61, 0xe9, 0x20ac, 0xd83d, 0xde00, 0};

static void check_utf8_to_utf16(void) {
  uint16_t units[8];
  memset(units, 0x55, sizeof units);
  CHECK(udonUtf8ToUtf16(units, 8, text8, 10) == 5);
  CHECK(memcmp(units, text16, sizeof text16) == 0);
  CHECK(units[6] == 0x5555);
  // A negative length reads up to the terminating 0.
  memset(units, 0x55, sizeof units);
  CHECK(udonUtf8ToUtf16(units, 8, text8, -1) == 5);
  CHECK(memcmp(units, text16, sizeof text16) == 0);
  // An explicit length may include 0 bytes.
  memset(units, 0x55, sizeof units);
  CHECK(udonUtf8ToUtf16(units, 8, "a\0b", 3) == 3);
  CHECK(units[0] == 0x61 && units[1] == 0 && units[2] == 0x62 && units[3] == 0);
  // Exactly enough capacity for the units and the terminator.
  memset(units, 0x55, sizeof units);
  CHECK(udonUtf8ToUtf16(units, 6, text8, 10) == 5);
  CHECK(memcmp(units, text16, sizeof text16) == 0);
  // Too small: the code points that fit, never half of the surrogate pair,
  // then the terminator. The result is the length of the whole text.
  memset(units, 0x55, sizeof units);
  CHECK(udonUtf8ToUtf16(units, 5, text8, 10) == 5);
  CHECK(units[0] == 0x61 && units[1] == 0xe9 && units[2] == 0x20ac &&
        units[3] == 0 && units[4] == 0x5555);
  memset(units, 0x55, sizeof units);
  CHECK(udonUtf8ToUtf16(units, 4, text8, 10) == 5);
  CHECK(units[2] == 0x20ac && units[3] == 0 && units[4] == 0x5555);
  memset(units, 0x55, sizeof units);
  CHECK(udonUtf8ToUtf16(units, 1, text8, 10) == 5);
  CHECK(units[0] == 0 && units[1] == 0x5555);
  // Measuring needs no destination.
  CHECK(udonUtf8ToUtf16(0, 0, text8, 10) == 5);
  CHECK(udonUtf8ToUtf16(units, 0, text8, 10) == 5 && units[0] == 0);
  // Empty input.
  memset(units, 0x55, sizeof units);
  CHECK(udonUtf8ToUtf16(units, 8, text8, 0) == 0 && units[0] == 0);
  CHECK(udonUtf8ToUtf16(units, 8, "", -1) == 0 && units[0] == 0);
  // Invalid input: one U+FFFD per maximal subpart.
  memset(units, 0x55, sizeof units);
  CHECK(udonUtf8ToUtf16(units, 8,
                        "\xc0\x80"
                        "A\xed\xa0\x80\xe2\x82",
                        8) == 7);
  CHECK(units[0] == 0xfffd && units[1] == 0xfffd && units[2] == 0x41 &&
        units[3] == 0xfffd && units[4] == 0xfffd && units[5] == 0xfffd &&
        units[6] == 0xfffd && units[7] == 0);
}

static void check_utf16_to_utf8(void) {
  char bytes[16];
  memset(bytes, 0x55, sizeof bytes);
  CHECK(udonUtf16ToUtf8(bytes, 16, text16, 5) == 10);
  CHECK(memcmp(bytes, text8, sizeof text8) == 0 && bytes[11] == 0x55);
  memset(bytes, 0x55, sizeof bytes);
  CHECK(udonUtf16ToUtf8(bytes, 16, text16, -1) == 10);
  CHECK(memcmp(bytes, text8, sizeof text8) == 0);
  memset(bytes, 0x55, sizeof bytes);
  CHECK(udonUtf16ToUtf8(bytes, 11, text16, 5) == 10);
  CHECK(memcmp(bytes, text8, sizeof text8) == 0);
  // Too small: complete sequences only.
  memset(bytes, 0x55, sizeof bytes);
  CHECK(udonUtf16ToUtf8(bytes, 10, text16, 5) == 10);
  CHECK(memcmp(bytes, text8, 6) == 0 && bytes[6] == 0 && bytes[7] == 0x55);
  memset(bytes, 0x55, sizeof bytes);
  CHECK(udonUtf16ToUtf8(bytes, 5, text16, 5) == 10);
  CHECK(memcmp(bytes, text8, 3) == 0 && bytes[3] == 0 && bytes[4] == 0x55);
  memset(bytes, 0x55, sizeof bytes);
  CHECK(udonUtf16ToUtf8(bytes, 1, text16, 5) == 10);
  CHECK(bytes[0] == 0 && bytes[1] == 0x55);
  CHECK(udonUtf16ToUtf8(0, 0, text16, 5) == 10);
  CHECK(udonUtf16ToUtf8(bytes, 16, text16, 0) == 0 && bytes[0] == 0);
  // Unpaired surrogates become U+FFFD.
  static const uint16_t lone[] = {0xd800, 0x41, 0xdc00, 0xd83d};
  memset(bytes, 0x55, sizeof bytes);
  CHECK(udonUtf16ToUtf8(bytes, 16, lone, 4) == 10);
  CHECK(memcmp(bytes,
               "\xef\xbf\xbd"
               "A\xef\xbf\xbd\xef\xbf\xbd",
               11) == 0);
}

static void check_code_point_count(void) {
  CHECK(udonUtf8CodePointCount(text8, 10) == 4);
  CHECK(udonUtf8CodePointCount(text8, -1) == 4);
  CHECK(udonUtf8CodePointCount(text8, 0) == 0);
  CHECK(udonUtf8CodePointCount("", -1) == 0);
  // The truncated emoji is one replaced maximal subpart.
  CHECK(udonUtf8CodePointCount(text8, 9) == 4);
  CHECK(udonUtf8CodePointCount("\xc0\x80"
                               "A\xed\xa0\x80\xe2\x82",
                               8) == 7);
  CHECK(udonUtf16CodePointCount(text16, 5) == 4);
  CHECK(udonUtf16CodePointCount(text16, -1) == 4);
  CHECK(udonUtf16CodePointCount(text16, 4) == 4);
  CHECK(udonUtf16CodePointCount(text16, 0) == 0);
  static const uint16_t lone[] = {0xd800, 0x41, 0xdc00, 0xd83d};
  CHECK(udonUtf16CodePointCount(lone, 4) == 4);
}

int udonhostutils_utf_tests(udonhostutils_test_failure *failure) {
  report = failure;
  check_utf8_decode();
  check_utf8_encode();
  check_utf16_decode();
  check_utf16_encode();
  check_utf8_to_utf16();
  check_utf16_to_utf8();
  check_code_point_count();
  return failures;
}
