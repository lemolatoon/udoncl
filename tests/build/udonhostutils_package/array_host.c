// Bridges between Host memory and the Udon int[] and string of an export
// with <udonhost/array.h>.
#include <udoncl/export.h>
#include <udonhost/array.h>

UDONCL_PROGRAM("udonhostutils_array");

static char text[64];
static int32_t values[16];
static uint8_t bytes[4] = {0x00, 0x7f, 0x80, 0xff};

// Converts `input` to UTF-8 in Host memory and writes its UTF-16 units
// back into `output` from element `offset` on. Returns the units of the
// text, or -1 when its UTF-8 does not fit in Host memory.
UDONCL_EXPORT int32_t echo_text(udon_string_t input, udon_int32_array_t output,
                                int32_t offset) {
  int32_t length = udonStringToUtf8(text, (int32_t)sizeof text, input);
  if (length >= (int32_t)sizeof text)
    return -1;
  return udonInt32ArrayWriteUtf16(output, offset, text, length);
}

// Copies up to 16 elements of `source` into Host memory and from there into
// `destination` from element `offset` on. Returns how many were written.
UDONCL_EXPORT int32_t copy_values(udon_int32_array_t source,
                                  udon_int32_array_t destination,
                                  int32_t offset) {
  int32_t count = udonInt32ArrayRead(values, source, 0, 16);
  return udonInt32ArrayWrite(destination, offset, values, count);
}

// Writes four bytes from 0 to 255 into `destination`.
UDONCL_EXPORT int32_t write_bytes(udon_int32_array_t destination) {
  return udonInt32ArrayWriteBytes(destination, 0, bytes, 4);
}
