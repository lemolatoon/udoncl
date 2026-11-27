// Bridges between C buffers and the Udon int[] and string of Host C
// (<udonhost/array.h>).
//
// Host C of the UdonHostUtils link library. The Udon objects are read and
// written only through the accessors of <udoncl/array.h> and
// <udoncl/string.h>, which stay declarations in the link library and are
// lowered to SystemInt32Array and SystemString externs in the Host that
// links it. Helpers that take an Udon object are always inlined, so the
// objects are passed only to the public functions. Like src/utf.c, the code
// has no `x < 0 ? -x : x` (llvm.abs) and no bool results.
#include <udonhost/array.h>
#include <udonhost/utf.h>

#include "utf_private.h"

#define UDONHOSTUTILS_INLINE static inline __attribute__((always_inline))

// The elements of array[offset, offset + count) that lie in the array.
UDONHOSTUTILS_INLINE int32_t clamped_count(udon_int32_array_t array,
                                           int32_t offset, int32_t count) {
  int32_t length = udonInt32ArrayLength(array);
  if (offset < 0 || offset > length || count <= 0)
    return 0;
  return count < length - offset ? count : length - offset;
}

int32_t udonInt32ArrayWrite(udon_int32_array_t array, int32_t offset,
                            const int32_t *source, int32_t count) {
  count = clamped_count(array, offset, count);
  for (int32_t index = 0; index < count; ++index)
    udonInt32ArraySet(array, offset + index, source[index]);
  return count;
}

int32_t udonInt32ArrayRead(int32_t *destination, udon_int32_array_t array,
                           int32_t offset, int32_t count) {
  count = clamped_count(array, offset, count);
  for (int32_t index = 0; index < count; ++index)
    destination[index] = udonInt32ArrayGet(array, offset + index);
  return count;
}

int32_t udonInt32ArrayWriteBytes(udon_int32_array_t array, int32_t offset,
                                 const uint8_t *source, int32_t count) {
  count = clamped_count(array, offset, count);
  for (int32_t index = 0; index < count; ++index)
    udonInt32ArraySet(array, offset + index, source[index]);
  return count;
}

int32_t udonInt32ArrayReadBytes(uint8_t *destination, udon_int32_array_t array,
                                int32_t offset, int32_t count) {
  count = clamped_count(array, offset, count);
  for (int32_t index = 0; index < count; ++index)
    destination[index] = (uint8_t)udonInt32ArrayGet(array, offset + index);
  return count;
}

int32_t udonInt32ArrayWriteUtf16(udon_int32_array_t array, int32_t offset,
                                 const char *utf8, int32_t length) {
  length = __udonhost_utf8_length(utf8, length);
  // The elements from offset to the end of the array, none when offset is
  // outside of it.
  int32_t available = clamped_count(array, offset, udonInt32ArrayLength(array));
  int32_t written = 0, required = 0, full = 0, position = 0;
  while (position < length) {
    int32_t code_point;
    position +=
        __udonhost_decode_utf8(utf8 + position, length - position, &code_point);
    if (code_point < 0)
      code_point = UDON_REPLACEMENT_CHARACTER;
    int32_t units = code_point < 0x10000 ? 1 : 2;
    if (!full && units <= available - written) {
      if (units == 1) {
        udonInt32ArraySet(array, offset + written, code_point);
      } else {
        udonInt32ArraySet(array, offset + written,
                          0xd800 + ((code_point - 0x10000) >> 10));
        udonInt32ArraySet(array, offset + written + 1,
                          0xdc00 + ((code_point - 0x10000) & 0x3ff));
      }
      written += units;
    } else {
      full = 1;
    }
    required += units;
  }
  return required;
}

int32_t udonStringToUtf16(uint16_t *destination, int32_t capacity,
                          udon_string_t string) {
  int32_t length = udonStringLength(string);
  if (capacity <= 0)
    return length;
  int32_t count = length < capacity - 1 ? length : capacity - 1;
  // Never half of a surrogate pair: the last unit that fits is not a high
  // surrogate followed by a low surrogate.
  if (count > 0 && count < length) {
    int32_t last = udonStringCodeUnitAt(string, count - 1);
    int32_t next = udonStringCodeUnitAt(string, count);
    if (last >= 0xd800 && last <= 0xdbff && next >= 0xdc00 && next <= 0xdfff)
      --count;
  }
  for (int32_t index = 0; index < count; ++index)
    destination[index] = (uint16_t)udonStringCodeUnitAt(string, index);
  destination[count] = 0;
  return length;
}

int32_t udonStringToUtf8(char *destination, int32_t capacity,
                         udon_string_t string) {
  int32_t length = udonStringLength(string);
  int32_t limit = capacity > 0 ? capacity - 1 : 0;
  int32_t written = 0, required = 0, full = 0, position = 0;
  while (position < length) {
    // The code point at position, as udonUtf16Decode decodes it.
    int32_t code_point = udonStringCodeUnitAt(string, position++);
    if (code_point >= 0xd800 && code_point <= 0xdfff) {
      int32_t high = code_point;
      code_point = UDON_REPLACEMENT_CHARACTER;
      if (high <= 0xdbff && position < length) {
        int32_t low = udonStringCodeUnitAt(string, position);
        if (low >= 0xdc00 && low <= 0xdfff) {
          code_point = 0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00);
          ++position;
        }
      }
    }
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
