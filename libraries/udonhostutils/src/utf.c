// UTF-8 and UTF-16 helpers of UdonHostUtils (<udonhost/utf.h>).
//
// Host C of the UdonHostUtils link library. It computes in int32_t: the
// Host lowers 32-bit integer arithmetic and shifts, and no value needs more.
// Three Host compiler limits shape the code:
// - Comparison results are int, not bool: the Host does not lower
//   `trunc i32 to i1`.
// - No expression has the form `x < 0 ? -x : x`, which Clang folds into
//   `llvm.abs`. The decoders below therefore return the positive length they
//   consumed and mark an invalid sequence with a negative code point.
// - Bytes and UTF-16 units are loaded by byte_at and unit_at, which are not
//   inlined (-fno-inline): Clang narrows the range checks of a zero-extended
//   load (`unit >= 0xd800 && unit <= 0xdfff`) into unsigned comparisons of
//   the i8 or i16 value, and the Host lowers unsigned comparisons of i32 and
//   i64 only ("unsigned Udon comparison supports only i32/i64").
#include <udonhost/utf.h>

#include "utf_private.h"

// The byte s[index], 0 to 255.
static int32_t byte_at(const char *s, int32_t index) {
  return (uint8_t)s[index];
}

// The UTF-16 unit s[index], 0 to 0xffff.
static int32_t unit_at(const uint16_t *s, int32_t index) { return s[index]; }

// Returns whether code_point is a Unicode scalar value.
static int32_t is_scalar_value(int32_t code_point) {
  return code_point >= 0 && code_point <= UDON_MAX_CODE_POINT &&
         (code_point < 0xd800 || code_point > 0xdfff);
}

// Decodes the UTF-8 sequence at s[0, length), length > 0. Returns the bytes
// it consumed and stores the code point, or -1 for an invalid sequence, whose
// maximal subpart was consumed.
int32_t __udonhost_decode_utf8(const char *s, int32_t length,
                               int32_t *code_point) {
  int32_t lead = byte_at(s, 0);
  if (lead < 0x80) {
    *code_point = lead;
    return 1;
  }
  // The continuation bytes and the range of the second byte (The Unicode
  // Standard, Table 3-7, Well-Formed UTF-8 Byte Sequences): the second byte
  // excludes overlong forms (E0, F0), surrogates (ED) and values above
  // U+10FFFF (F4). C0, C1 and F5 to FF never start a sequence.
  int32_t continuations, value, low = 0x80, high = 0xbf;
  *code_point = -1;
  if (lead < 0xc2 || lead > 0xf4)
    return 1;
  if (lead < 0xe0) {
    continuations = 1;
    value = lead & 0x1f;
  } else if (lead < 0xf0) {
    continuations = 2;
    value = lead & 0x0f;
    if (lead == 0xe0)
      low = 0xa0;
    else if (lead == 0xed)
      high = 0x9f;
  } else {
    continuations = 3;
    value = lead & 0x07;
    if (lead == 0xf0)
      low = 0x90;
    else if (lead == 0xf4)
      high = 0x8f;
  }
  for (int32_t index = 1; index <= continuations; ++index) {
    // A truncated or interrupted sequence: the bytes so far are its maximal
    // subpart.
    if (index >= length)
      return index;
    int32_t byte = byte_at(s, index);
    if (byte < low || byte > high)
      return index;
    value = (value << 6) | (byte & 0x3f);
    low = 0x80;
    high = 0xbf;
  }
  *code_point = value;
  return continuations + 1;
}

// Decodes the UTF-16 code point at s[0, length), length > 0, like
// decode_utf8.
static int32_t decode_utf16(const uint16_t *s, int32_t length,
                            int32_t *code_point) {
  int32_t unit = unit_at(s, 0);
  if (unit < 0xd800 || unit > 0xdfff) {
    *code_point = unit;
    return 1;
  }
  if (unit <= 0xdbff && length >= 2) {
    int32_t next = unit_at(s, 1);
    if (next >= 0xdc00 && next <= 0xdfff) {
      *code_point = 0x10000 + ((unit - 0xd800) << 10) + (next - 0xdc00);
      return 2;
    }
  }
  *code_point = -1;
  return 1;
}

// The UTF-8 bytes of a scalar value.
int32_t __udonhost_utf8_bytes(int32_t code_point) {
  return code_point < 0x80      ? 1
         : code_point < 0x800   ? 2
         : code_point < 0x10000 ? 3
                                : 4;
}

// Writes the `bytes` UTF-8 bytes of a scalar value.
void __udonhost_encode_utf8(int32_t code_point, char *s, int32_t bytes) {
  if (bytes == 1) {
    s[0] = (char)code_point;
  } else if (bytes == 2) {
    s[0] = (char)(0xc0 | (code_point >> 6));
    s[1] = (char)(0x80 | (code_point & 0x3f));
  } else if (bytes == 3) {
    s[0] = (char)(0xe0 | (code_point >> 12));
    s[1] = (char)(0x80 | ((code_point >> 6) & 0x3f));
    s[2] = (char)(0x80 | (code_point & 0x3f));
  } else {
    s[0] = (char)(0xf0 | (code_point >> 18));
    s[1] = (char)(0x80 | ((code_point >> 12) & 0x3f));
    s[2] = (char)(0x80 | ((code_point >> 6) & 0x3f));
    s[3] = (char)(0x80 | (code_point & 0x3f));
  }
}

// Writes the UTF-16 units of a scalar value: one unit below U+10000, a
// surrogate pair from it on.
static void encode_utf16(int32_t code_point, uint16_t *s) {
  if (code_point < 0x10000) {
    s[0] = (uint16_t)code_point;
  } else {
    s[0] = (uint16_t)(0xd800 + ((code_point - 0x10000) >> 10));
    s[1] = (uint16_t)(0xdc00 + ((code_point - 0x10000) & 0x3ff));
  }
}

int32_t udonUtf8Decode(const char *s, int32_t length, int32_t *code_point) {
  if (length <= 0)
    return 0;
  int32_t decoded;
  int32_t consumed = __udonhost_decode_utf8(s, length, &decoded);
  if (decoded < 0) {
    *code_point = UDON_REPLACEMENT_CHARACTER;
    return -consumed;
  }
  *code_point = decoded;
  return consumed;
}

int32_t udonUtf8Encode(int32_t code_point, char *s, int32_t capacity) {
  if (!is_scalar_value(code_point)) {
    if (capacity >= 3)
      __udonhost_encode_utf8(UDON_REPLACEMENT_CHARACTER, s, 3);
    return -3;
  }
  int32_t bytes = __udonhost_utf8_bytes(code_point);
  if (capacity >= bytes)
    __udonhost_encode_utf8(code_point, s, bytes);
  return bytes;
}

int32_t udonUtf16Decode(const uint16_t *s, int32_t length,
                        int32_t *code_point) {
  if (length <= 0)
    return 0;
  int32_t decoded;
  int32_t consumed = decode_utf16(s, length, &decoded);
  if (decoded < 0) {
    *code_point = UDON_REPLACEMENT_CHARACTER;
    return -consumed;
  }
  *code_point = decoded;
  return consumed;
}

int32_t udonUtf16Encode(int32_t code_point, uint16_t *s, int32_t capacity) {
  if (!is_scalar_value(code_point)) {
    if (capacity >= 1)
      s[0] = UDON_REPLACEMENT_CHARACTER;
    return -1;
  }
  int32_t units = code_point < 0x10000 ? 1 : 2;
  if (capacity >= units)
    encode_utf16(code_point, s);
  return units;
}

// The length of a source whose length is negative: up to its first 0 unit.
int32_t __udonhost_utf8_length(const char *s, int32_t length) {
  if (length >= 0)
    return length;
  length = 0;
  while (s[length])
    ++length;
  return length;
}

static int32_t utf16_length(const uint16_t *s, int32_t length) {
  if (length >= 0)
    return length;
  length = 0;
  while (s[length])
    ++length;
  return length;
}

int32_t udonUtf8ToUtf16(uint16_t *destination, int32_t capacity,
                        const char *source, int32_t length) {
  length = __udonhost_utf8_length(source, length);
  // Units are written up to `limit`, which leaves room for the terminator,
  // until the first code point that does not fit.
  int32_t limit = capacity > 0 ? capacity - 1 : 0;
  int32_t written = 0, required = 0, full = 0, position = 0;
  while (position < length) {
    int32_t code_point;
    position += __udonhost_decode_utf8(source + position, length - position,
                                       &code_point);
    if (code_point < 0)
      code_point = UDON_REPLACEMENT_CHARACTER;
    int32_t units = code_point < 0x10000 ? 1 : 2;
    if (!full && units <= limit - written) {
      encode_utf16(code_point, destination + written);
      written += units;
    } else {
      full = 1;
    }
    required += units;
  }
  if (capacity > 0)
    destination[written] = 0;
  return required;
}

int32_t udonUtf16ToUtf8(char *destination, int32_t capacity,
                        const uint16_t *source, int32_t length) {
  length = utf16_length(source, length);
  int32_t limit = capacity > 0 ? capacity - 1 : 0;
  int32_t written = 0, required = 0, full = 0, position = 0;
  while (position < length) {
    int32_t code_point;
    position += decode_utf16(source + position, length - position, &code_point);
    if (code_point < 0)
      code_point = UDON_REPLACEMENT_CHARACTER;
    int32_t bytes = __udonhost_utf8_bytes(code_point);
    if (!full && bytes <= limit - written) {
      __udonhost_encode_utf8(code_point, destination + written, bytes);
      written += bytes;
    } else {
      full = 1;
    }
    required += bytes;
  }
  if (capacity > 0)
    destination[written] = 0;
  return required;
}

int32_t udonUtf8CodePointCount(const char *s, int32_t length) {
  length = __udonhost_utf8_length(s, length);
  int32_t count = 0, position = 0;
  while (position < length) {
    int32_t code_point;
    position +=
        __udonhost_decode_utf8(s + position, length - position, &code_point);
    ++count;
  }
  return count;
}

int32_t udonUtf16CodePointCount(const uint16_t *s, int32_t length) {
  length = utf16_length(s, length);
  int32_t count = 0, position = 0;
  while (position < length) {
    int32_t code_point;
    position += decode_utf16(s + position, length - position, &code_point);
    ++count;
  }
  return count;
}
