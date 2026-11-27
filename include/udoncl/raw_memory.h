#ifndef UDONCL_RAW_MEMORY_H
#define UDONCL_RAW_MEMORY_H

#include <stdint.h>
#include <udoncl/array.h>

/*
 * Host C memory as an Udon int[] for bulk externs such as
 * System.Array.Sort(Array, int, int).
 *
 * The Udon Host keeps every C object whose address is taken (globals, local
 * arrays, the constant pool) in one SystemInt32Array, the raw heap. A C
 * pointer is a byte offset into it, and the raw heap word `offset / 4` holds
 * bytes `offset` to `offset + 3`, little-endian: an aligned int32_t is one
 * element, a float is one element holding its bits, and int8_t/int16_t
 * values are packed into elements. udonRawMemoryArray() returns that array
 * itself, not a copy, so an extern that writes elements writes the C
 * objects. udonRawMemoryWordIndex(p) is the element index of the address
 * `p`, which must be 4-byte aligned (a misaligned address names the element
 * that contains it).
 *
 * An extern may only touch the elements of non-const objects the caller
 * owns: writing a const object, or elements outside the objects, is
 * undefined behavior, as it is in C.
 *
 * A native build has no raw heap, so these functions exist only in the
 * Udon (SPIR) build. A helper that uses them provides a native
 * implementation of its own operation (for example a C sort) instead.
 */
#if defined(__clang__) && defined(__SPIR__)
udon_int32_array_t udonRawMemoryArray(void);
int32_t udonRawMemoryWordIndex(const void *pointer);
#endif

#endif
