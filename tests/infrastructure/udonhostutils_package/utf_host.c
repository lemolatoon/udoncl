// UTF-8 and UTF-16 conversions in Host memory with <udonhost/utf.h>.
#include <udoncl/export.h>
#include <udonhost/utf.h>

UDONCL_PROGRAM("udonhostutils_utf");

static char bytes[16];
static uint16_t units[16];

// Encodes code_point as UTF-8, converts it to UTF-16 and decodes it again.
// Returns the decoded code point, or -1 when code_point is not a scalar
// value.
UDONCL_EXPORT int32_t round_trip(int32_t code_point) {
  int32_t length = udonUtf8Encode(code_point, bytes, (int32_t)sizeof bytes);
  if (length < 0)
    return -1;
  int32_t count = udonUtf8ToUtf16(
      units, (int32_t)(sizeof units / sizeof units[0]), bytes, length);
  int32_t decoded;
  return udonUtf16Decode(units, count, &decoded) < 0 ? -1 : decoded;
}

// Returns the code points of the first `length` bytes of the last UTF-8
// encoding.
UDONCL_EXPORT int32_t code_points(int32_t length) {
  if (length < 0 || length > (int32_t)sizeof bytes)
    length = (int32_t)sizeof bytes;
  return udonUtf8CodePointCount(bytes, length);
}
