/*
 * Bridges between C buffers and the Udon objects of Host C
 * (UdonHostUtils::utils): int[] (udon_int32_array_t, <udoncl/array.h>) and
 * System.String (udon_string_t, <udoncl/string.h>).
 *
 * Array ranges: a function that reads or writes `count` elements of `array`
 * from element `offset` on clamps the range to the array. It transfers
 * max(0, min(count, length - offset)) elements, none when offset is
 * negative or beyond the array or count is negative, and returns how many
 * it transferred.
 *
 * Text follows <udonhost/utf.h>: invalid sequences become U+FFFD, and the
 * functions that convert text write complete code points only and return
 * the units of the whole conversion (snprintf-style). The C destinations
 * get a terminating 0 unit when capacity > 0; an array gets no terminator.
 */
#ifndef UDONHOST_ARRAY_H
#define UDONHOST_ARRAY_H

#include <stdint.h>
#include <udoncl/array.h>
#include <udoncl/string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Copies source[0, count) to array[offset, offset + count), clamped. */
int32_t udonInt32ArrayWrite(udon_int32_array_t array, int32_t offset,
                            const int32_t *source, int32_t count);

/* Copies array[offset, offset + count), clamped, to destination. */
int32_t udonInt32ArrayRead(int32_t *destination, udon_int32_array_t array,
                           int32_t offset, int32_t count);

/* Stores the bytes source[0, count) as elements from 0 to 255 in
 * array[offset, offset + count), clamped. */
int32_t udonInt32ArrayWriteBytes(udon_int32_array_t array, int32_t offset,
                                 const uint8_t *source, int32_t count);

/* Stores the low 8 bits of array[offset, offset + count), clamped, in
 * destination. */
int32_t udonInt32ArrayReadBytes(uint8_t *destination, udon_int32_array_t array,
                                int32_t offset, int32_t count);

/* Writes the UTF-16 code units of the UTF-8 text utf8[0, length) to the
 * elements of array from offset on, one unit per element, so that U# can
 * build a string from them (new string(char[]) of the units). Writes the
 * code points that fit completely before the end of the array, and nothing
 * when offset is negative or beyond the array. Returns the units of the
 * whole text; the text is complete when the result is at most
 * length(array) - offset. A negative length reads up to the first 0 byte. */
int32_t udonInt32ArrayWriteUtf16(udon_int32_array_t array, int32_t offset,
                                 const char *utf8, int32_t length);

/* Copies the UTF-16 code units of string unchanged (unpaired surrogates
 * included) to destination[0, capacity), snprintf-style: at most
 * capacity - 1 units, never half of a surrogate pair, then a 0 unit when
 * capacity > 0. Returns the length of string. */
int32_t udonStringToUtf16(uint16_t *destination, int32_t capacity,
                          udon_string_t string);

/* Converts string to UTF-8 in destination[0, capacity) like
 * udonUtf16ToUtf8: unpaired surrogates become U+FFFD. Returns the UTF-8
 * bytes of the whole string. */
int32_t udonStringToUtf8(char *destination, int32_t capacity,
                         udon_string_t string);

#ifdef __cplusplus
}
#endif

#endif /* UDONHOST_ARRAY_H */
