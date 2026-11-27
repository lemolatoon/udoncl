// The UTF helpers that src/utf.c shares with src/array.c. They are external
// definitions of the link library with reserved names, so that a Host that
// calls the bridges links them like any other library function.
#ifndef UDONHOSTUTILS_UTF_PRIVATE_H
#define UDONHOSTUTILS_UTF_PRIVATE_H

#include <stdint.h>

// Decodes the UTF-8 sequence at s[0, length), length > 0. Returns the bytes
// it consumed and stores the code point, or -1 for an invalid sequence,
// whose maximal subpart was consumed. The result is never negated: Clang
// folds `n < 0 ? -n : n` into llvm.abs, which the Host does not lower.
int32_t __udonhost_decode_utf8(const char *s, int32_t length,
                               int32_t *code_point);

// The UTF-8 bytes of a scalar value.
int32_t __udonhost_utf8_bytes(int32_t code_point);

// Writes the `bytes` UTF-8 bytes of a scalar value.
void __udonhost_encode_utf8(int32_t code_point, char *s, int32_t bytes);

// The length of a UTF-8 source: `length`, or up to its first 0 byte when
// `length` is negative.
int32_t __udonhost_utf8_length(const char *s, int32_t length);

#endif
