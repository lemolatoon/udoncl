/*
 * Typed sorts of UdonHostUtils (UdonHostUtils::utils).
 *
 * udonSortInt32 sorts `count` int32_t values in place in ascending order.
 * udonSortFloat sorts `count` floats in place in ascending order of the IEEE
 * 754 total order of the numbers, -infinity < ... < -0.0 < +0.0 < ... <
 * +infinity (-0.0 sorts before +0.0), with every NaN after the numbers. The
 * NaNs keep their bits (sign and payload); their order among themselves is
 * unspecified: neither sort is stable, which only the NaNs can observe.
 *
 * A count of 0 or 1, or a negative count, sorts nothing; `values` may then
 * be null. Otherwise `values` points to `count` objects of its type, which
 * are 4-byte aligned as C requires: in Udon the values are the raw heap
 * elements from udonRawMemoryWordIndex(values) on (<udoncl/raw_memory.h>),
 * so a misaligned pointer sorts the elements that contain it, which is
 * undefined behavior as it is in C.
 *
 * In Udon udonSortInt32 calls System.Array.Sort(Array, int, int) on the raw
 * heap; udonSortFloat moves the NaNs to the end, maps the bits of the other
 * floats to int32_t values in the same order (a negative pattern b becomes
 * b ^ 0x7fffffff), sorts them with udonSortInt32 and maps them back. A
 * native build sorts with a heap sort in C instead.
 */
#ifndef UDONHOST_SORT_H
#define UDONHOST_SORT_H

#include <stdint.h>

void udonSortInt32(int32_t *values, int32_t count);
void udonSortFloat(float *values, int32_t count);

#endif
