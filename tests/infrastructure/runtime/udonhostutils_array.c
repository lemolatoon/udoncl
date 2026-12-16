// Behavior of the UdonHostUtils bridges between C buffers and Udon arrays
// and strings (<udonhost/array.h>), compiled natively by
// tests/infrastructure/udonhostutils_native.py. udon_int32_array_t and
// udon_string_t are the native structures of <udoncl/array.h> and
// <udoncl/string.h>.

#include <string.h>
#include <udonhost/array.h>

#include "udonhostutils_test.h"

enum { untouched = 0x55555555 };

static int32_t elements[8];
static udon_int32_array_native_t array = {elements, 8};

static void reset(void) {
  for (int index = 0; index < 8; ++index)
    elements[index] = untouched;
}

// Whether elements[first, first + count) equal expected and every other
// element is untouched.
static int elements_are(int32_t first, const int32_t *expected, int32_t count) {
  for (int32_t index = 0; index < 8; ++index) {
    int32_t want = index >= first && index < first + count
                       ? expected[index - first]
                       : (int32_t)untouched;
    if (elements[index] != want)
      return 0;
  }
  return 1;
}

static void check_int32(void) {
  static const int32_t source[] = {1, -2, 3, INT32_MAX, INT32_MIN};
  reset();
  CHECK(udonInt32ArrayWrite(&array, 2, source, 3) == 3);
  CHECK(elements_are(2, source, 3));
  reset();
  CHECK(udonInt32ArrayWrite(&array, 0, source, 5) == 5);
  CHECK(elements_are(0, source, 5));
  // The range is clamped to the end of the array.
  reset();
  CHECK(udonInt32ArrayWrite(&array, 6, source, 5) == 2);
  CHECK(elements_are(6, source, 2));
  // Nothing is written outside the array or for a negative count.
  reset();
  CHECK(udonInt32ArrayWrite(&array, 8, source, 5) == 0);
  CHECK(udonInt32ArrayWrite(&array, 9, source, 5) == 0);
  CHECK(udonInt32ArrayWrite(&array, -1, source, 5) == 0);
  CHECK(udonInt32ArrayWrite(&array, INT32_MIN, source, 5) == 0);
  CHECK(udonInt32ArrayWrite(&array, 0, source, 0) == 0);
  CHECK(udonInt32ArrayWrite(&array, 0, source, -3) == 0);
  CHECK(udonInt32ArrayWrite(&array, 4, source, INT32_MAX) == 4);
  CHECK(elements_are(4, source, 4));
  // An empty array.
  udon_int32_array_native_t empty = {elements, 0};
  CHECK(udonInt32ArrayWrite(&empty, 0, source, 5) == 0);

  int32_t values[8] = {0};
  for (int index = 0; index < 8; ++index)
    elements[index] = index * 10 - 30;
  CHECK(udonInt32ArrayRead(values, &array, 1, 3) == 3);
  CHECK(values[0] == -20 && values[1] == -10 && values[2] == 0 &&
        values[3] == 0);
  CHECK(udonInt32ArrayRead(values, &array, 5, 8) == 3);
  CHECK(values[0] == 20 && values[1] == 30 && values[2] == 40);
  memset(values, 0, sizeof values);
  CHECK(udonInt32ArrayRead(values, &array, 8, 1) == 0);
  CHECK(udonInt32ArrayRead(values, &array, -1, 1) == 0);
  CHECK(udonInt32ArrayRead(values, &array, 0, -1) == 0);
  CHECK(udonInt32ArrayRead(values, &empty, 0, 1) == 0);
  CHECK(values[0] == 0);
}

static void check_bytes(void) {
  static const uint8_t source[] = {0x00, 0x7f, 0x80, 0xff};
  static const int32_t expected[] = {0, 127, 128, 255};
  reset();
  // Bytes are not sign-extended.
  CHECK(udonInt32ArrayWriteBytes(&array, 3, source, 4) == 4);
  CHECK(elements_are(3, expected, 4));
  reset();
  CHECK(udonInt32ArrayWriteBytes(&array, 6, source, 4) == 2);
  CHECK(elements_are(6, expected, 2));
  CHECK(udonInt32ArrayWriteBytes(&array, -2, source, 4) == 0);
  CHECK(udonInt32ArrayWriteBytes(&array, 0, source, -4) == 0);

  uint8_t bytes[4] = {0x55, 0x55, 0x55, 0x55};
  elements[0] = 0x141;
  elements[1] = -1;
  elements[2] = 256;
  elements[3] = 0x7f;
  // The low 8 bits of each element.
  CHECK(udonInt32ArrayReadBytes(bytes, &array, 0, 3) == 3);
  CHECK(bytes[0] == 0x41 && bytes[1] == 0xff && bytes[2] == 0 &&
        bytes[3] == 0x55);
  CHECK(udonInt32ArrayReadBytes(bytes, &array, 7, 4) == 1);
  CHECK(udonInt32ArrayReadBytes(bytes, &array, 9, 4) == 0);
  CHECK(udonInt32ArrayReadBytes(bytes, &array, 0, -4) == 0);
}

// "aé€\U0001F600": one code point of every UTF-8 length.
static const char text8[] = "a\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80";
static const int32_t text16[] = {0x61, 0xe9, 0x20ac, 0xd83d, 0xde00};

static void check_write_utf16(void) {
  reset();
  CHECK(udonInt32ArrayWriteUtf16(&array, 1, text8, 10) == 5);
  CHECK(elements_are(1, text16, 5));
  reset();
  CHECK(udonInt32ArrayWriteUtf16(&array, 0, text8, -1) == 5);
  CHECK(elements_are(0, text16, 5));
  // Exactly enough elements.
  reset();
  CHECK(udonInt32ArrayWriteUtf16(&array, 3, text8, 10) == 5);
  CHECK(elements_are(3, text16, 5));
  // Too few: the code points that fit, never half of the surrogate pair,
  // and no terminator.
  reset();
  CHECK(udonInt32ArrayWriteUtf16(&array, 4, text8, 10) == 5);
  CHECK(elements_are(4, text16, 3));
  reset();
  CHECK(udonInt32ArrayWriteUtf16(&array, 7, text8, 10) == 5);
  CHECK(elements_are(7, text16, 1));
  reset();
  CHECK(udonInt32ArrayWriteUtf16(&array, 8, text8, 10) == 5);
  CHECK(udonInt32ArrayWriteUtf16(&array, -1, text8, 10) == 5);
  CHECK(elements_are(0, text16, 0));
  // Empty text and invalid UTF-8.
  CHECK(udonInt32ArrayWriteUtf16(&array, 0, text8, 0) == 0);
  CHECK(udonInt32ArrayWriteUtf16(&array, 0, "", -1) == 0);
  CHECK(elements_are(0, text16, 0));
  static const int32_t replaced[] = {0xfffd, 0x41, 0xfffd};
  CHECK(udonInt32ArrayWriteUtf16(&array, 0,
                                 "\xc0"
                                 "A\xe2\x82",
                                 4) == 3);
  CHECK(elements_are(0, replaced, 3));
}

static const uint16_t units[] = {0x41, 0xd83d, 0xde00, 0xd800, 0x42};

static void check_string_to_utf16(void) {
  udon_string_native_t value = {units, 5};
  uint16_t buffer[8];
  memset(buffer, 0x55, sizeof buffer);
  // Units are copied unchanged, the unpaired surrogate too.
  CHECK(udonStringToUtf16(buffer, 8, &value) == 5);
  CHECK(memcmp(buffer, units, sizeof units) == 0 && buffer[5] == 0 &&
        buffer[6] == 0x5555);
  memset(buffer, 0x55, sizeof buffer);
  CHECK(udonStringToUtf16(buffer, 6, &value) == 5);
  CHECK(memcmp(buffer, units, sizeof units) == 0 && buffer[5] == 0);
  // Too small: never half of the surrogate pair.
  memset(buffer, 0x55, sizeof buffer);
  CHECK(udonStringToUtf16(buffer, 3, &value) == 5);
  CHECK(buffer[0] == 0x41 && buffer[1] == 0 && buffer[2] == 0x5555);
  memset(buffer, 0x55, sizeof buffer);
  CHECK(udonStringToUtf16(buffer, 4, &value) == 5);
  CHECK(buffer[0] == 0x41 && buffer[1] == 0xd83d && buffer[2] == 0xde00 &&
        buffer[3] == 0);
  // An unpaired high surrogate before the end is copied.
  memset(buffer, 0x55, sizeof buffer);
  CHECK(udonStringToUtf16(buffer, 5, &value) == 5);
  CHECK(buffer[3] == 0xd800 && buffer[4] == 0);
  CHECK(udonStringToUtf16(buffer, 1, &value) == 5 && buffer[0] == 0);
  CHECK(udonStringToUtf16(0, 0, &value) == 5);
  udon_string_native_t empty = {units, 0};
  CHECK(udonStringToUtf16(buffer, 8, &empty) == 0 && buffer[0] == 0);
  // The native null string has no units.
  CHECK(udonStringToUtf16(buffer, 8, 0) == 0 && buffer[0] == 0);
}

static void check_string_to_utf8(void) {
  udon_string_native_t value = {units, 5};
  char bytes[16];
  memset(bytes, 0x55, sizeof bytes);
  CHECK(udonStringToUtf8(bytes, 16, &value) == 9);
  CHECK(memcmp(bytes,
               "A\xf0\x9f\x98\x80\xef\xbf\xbd"
               "B",
               10) == 0 &&
        bytes[10] == 0x55);
  // Too small: complete sequences only.
  memset(bytes, 0x55, sizeof bytes);
  CHECK(udonStringToUtf8(bytes, 5, &value) == 9);
  CHECK(bytes[0] == 'A' && bytes[1] == 0 && bytes[2] == 0x55);
  memset(bytes, 0x55, sizeof bytes);
  CHECK(udonStringToUtf8(bytes, 9, &value) == 9);
  CHECK(memcmp(bytes, "A\xf0\x9f\x98\x80\xef\xbf\xbd", 9) == 0);
  CHECK(udonStringToUtf8(0, 0, &value) == 9);
  udon_string_native_t text = {(const uint16_t[]){0x61, 0xe9, 0x20ac}, 3};
  CHECK(udonStringToUtf8(bytes, 16, &text) == 6);
  CHECK(strcmp(bytes, "a\xc3\xa9\xe2\x82\xac") == 0);
  udon_string_native_t empty = {units, 0};
  CHECK(udonStringToUtf8(bytes, 16, &empty) == 0 && bytes[0] == 0);
  CHECK(udonStringToUtf8(bytes, 16, 0) == 0 && bytes[0] == 0);
}

int udonhostutils_array_tests(udonhostutils_test_failure *failure) {
  report = failure;
  check_int32();
  check_bytes();
  check_write_utf16();
  check_string_to_utf16();
  check_string_to_utf8();
  return failures;
}
