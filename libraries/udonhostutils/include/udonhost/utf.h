/*
 * UTF-8 and UTF-16 helpers of UdonHostUtils (UdonHostUtils::utils).
 *
 * UTF-8 text is a sequence of `char` bytes and UTF-16 text a sequence of
 * `uint16_t` code units, the units of a System.String. Lengths and
 * capacities count units (bytes or code units) and are int32_t, like Udon
 * array lengths.
 *
 * Errors: an invalid sequence decodes to U+FFFD (UDON_REPLACEMENT_CHARACTER),
 * one replacement character per maximal subpart (The Unicode Standard 3.9,
 * "U+FFFD Substitution of Maximal Subparts", as in the WHATWG Encoding
 * Standard). For UTF-8 a maximal subpart is the longest prefix of a
 * well-formed sequence that the input starts with, or one byte: an overlong
 * form (C0 80, E0 80 80), an encoded surrogate (ED A0 80) or a code point
 * above U+10FFFF (F4 90 80 80) is replaced byte by byte, because its second
 * byte already rules it out, while a truncated sequence (E2 82 at the end
 * of the input, or followed by a byte that is not a continuation byte) is
 * replaced once. For UTF-16 an unpaired surrogate is one maximal subpart.
 * Encoding a value that is not a Unicode scalar value (negative, a
 * surrogate from U+D800 to U+DFFF, or above U+10FFFF) encodes U+FFFD.
 *
 * The single code point functions return the number of units they consumed
 * or produced, negated when the input was invalid and U+FFFD was used
 * instead. The buffer converters always succeed with replacements and
 * follow snprintf: they write at most capacity - 1 units of complete code
 * points (never half of a surrogate pair or of a UTF-8 sequence) and a
 * terminating 0 unit when capacity > 0, and return the number of units of
 * the whole conversion without the terminator. The conversion is complete
 * when the result is less than capacity; destination may be null when
 * capacity is 0. A negative source length means the source ends at its
 * first 0 unit.
 */
#ifndef UDONHOST_UTF_H
#define UDONHOST_UTF_H

#include <stdint.h>

#define UDON_REPLACEMENT_CHARACTER 0xfffd
#define UDON_MAX_CODE_POINT 0x10ffff

#ifdef __cplusplus
extern "C" {
#endif

/* Decodes the code point at the start of the UTF-8 bytes s[0, length).
 * Stores it in *code_point and returns the bytes it consumed (1 to 4). An
 * invalid or truncated sequence stores U+FFFD and returns minus the length
 * of its maximal subpart (-1 to -3). Returns 0 and stores nothing when
 * length <= 0. */
int32_t udonUtf8Decode(const char *s, int32_t length, int32_t *code_point);

/* Encodes code_point as UTF-8 into s[0, capacity) and returns its length in
 * bytes (1 to 4), or -3 when code_point is not a scalar value and U+FFFD was
 * encoded instead. Nothing is written when capacity is smaller than the
 * length. */
int32_t udonUtf8Encode(int32_t code_point, char *s, int32_t capacity);

/* Decodes the code point at the start of the UTF-16 units s[0, length).
 * Stores it in *code_point and returns the units it consumed (1 or 2). An
 * unpaired surrogate stores U+FFFD and returns -1. Returns 0 and stores
 * nothing when length <= 0. */
int32_t udonUtf16Decode(const uint16_t *s, int32_t length, int32_t *code_point);

/* Encodes code_point as UTF-16 into s[0, capacity) and returns its length in
 * units (1 or 2), or -1 when code_point is not a scalar value and U+FFFD was
 * encoded instead. Nothing is written when capacity is smaller than the
 * length. */
int32_t udonUtf16Encode(int32_t code_point, uint16_t *s, int32_t capacity);

/* Converts the UTF-8 bytes source[0, length) to UTF-16 (snprintf-style, see
 * above). Returns the UTF-16 units of the whole text. */
int32_t udonUtf8ToUtf16(uint16_t *destination, int32_t capacity,
                        const char *source, int32_t length);

/* Converts the UTF-16 units source[0, length) to UTF-8 (snprintf-style, see
 * above). Returns the UTF-8 bytes of the whole text. */
int32_t udonUtf16ToUtf8(char *destination, int32_t capacity,
                        const uint16_t *source, int32_t length);

/* Returns the code points of the UTF-8 bytes s[0, length); each replaced
 * maximal subpart counts as one. */
int32_t udonUtf8CodePointCount(const char *s, int32_t length);

/* Returns the code points of the UTF-16 units s[0, length); each unpaired
 * surrogate counts as one. */
int32_t udonUtf16CodePointCount(const uint16_t *s, int32_t length);

#ifdef __cplusplus
}
#endif

#endif /* UDONHOST_UTF_H */
