/*-
 * Copyright (c) 1992, 1993
 *	The Regents of the University of California.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 * 3. Neither the name of the University nor the names of its contributors
 *    may be used to endorse or promote products derived from this software
 *    without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE REGENTS AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE REGENTS OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 */

// qsort, qsort_r and __bsd_qsort_r of UdonLibC: the quicksort of Picolibc
// 1.8.12 (third_party/picolibc is pinned; the source is libc/search/qsort.c,
// Bentley and McIlroy's "Engineering a Sort Function"), adapted to the Host:
//
// - Picolibc keeps the larger part of a partition on a stack of 8 levels
//   and continues with the smaller one, and calls itself when the stack is
//   full. The Host has no recursion, so the stack has one level per bit of
//   size_t and the call is gone: the smaller part holds at most half of the
//   elements, so the depth stays below log2 of the count (qsort_body.h).
// - Elements are swapped as 32-bit words when the base and the size are
//   multiples of 4, and as bytes otherwise. Picolibc swaps `unsigned long`,
//   which is 64-bit on the Host and costs a 64-bit Udon value per word.
// - Each function is UDONCL_NOINLINE. udonclc gives a call with a constant
//   comparator its own copy whose comparisons are direct calls, which it
//   inlines (vrc-specialize-host-function-pointer-arguments); a comparator
//   chosen at run time is called through the dispatcher of its signature.
//
// The three argument orders share the body of qsort_body.h: qsort, the GNU
// qsort_r(base, n, size, compar, thunk) that <stdlib.h> declares with
// _GNU_SOURCE, and the BSD __bsd_qsort_r(base, n, size, thunk, compar) that
// its qsort_r names otherwise (the assembler name of the declaration).
#define _GNU_SOURCE
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <udoncl/export.h>

void __bsd_qsort_r(void *base, size_t nmemb, size_t size, void *thunk,
                   int (*compar)(void *, const void *, const void *));

// How elements are swapped: 0 is one 32-bit word, 1 is several words and 2
// is bytes (an unaligned base, or a size that is not a multiple of 4).
typedef uint32_t swap_word_t;
#define SWAP_TYPE(base, size)                                                  \
  (((uintptr_t)(base) % sizeof(swap_word_t)) || ((size) % sizeof(swap_word_t)) \
       ? 2                                                                     \
   : (size) == sizeof(swap_word_t) ? 0                                         \
                                   : 1)

// Swaps the n bytes at a and b, in words unless swap_type is 2.
static void swap_bytes(char *a, char *b, size_t n, int swap_type) {
  if (swap_type <= 1) {
    swap_word_t *pa = (swap_word_t *)a;
    swap_word_t *pb = (swap_word_t *)b;
    for (size_t i = n / sizeof(swap_word_t); i > 0; --i) {
      swap_word_t t = *pa;
      *pa++ = *pb;
      *pb++ = t;
    }
    return;
  }
  for (; n > 0; --n) {
    char t = *a;
    *a++ = *b;
    *b++ = t;
  }
}

// Swaps the elements at a and b.
#define SWAP(a, b)                                                             \
  do {                                                                         \
    if (swap_type == 0) {                                                      \
      swap_word_t t = *(swap_word_t *)(a);                                     \
      *(swap_word_t *)(a) = *(swap_word_t *)(b);                               \
      *(swap_word_t *)(b) = t;                                                 \
    } else {                                                                   \
      swap_bytes((a), (b), es, swap_type);                                     \
    }                                                                          \
  } while (0)

// Swaps the n bytes at a and b, which hold whole elements.
#define VECSWAP(a, b, n)                                                       \
  do {                                                                         \
    if ((n) > 0)                                                               \
      swap_bytes((a), (b), (n), swap_type);                                    \
  } while (0)

// The levels of the stack of parts that remain to be sorted (qsort_body.h).
#define QSORT_STACK_LEVELS (sizeof(size_t) * CHAR_BIT)

#define QSORT_NAME qsort
#define QSORT_PARAMETERS int (*cmp)(const void *, const void *)
#define QSORT_CMP(x, y) cmp((x), (y))
#include "qsort_body.h"

#define QSORT_NAME qsort_r
#define QSORT_PARAMETERS                                                       \
  int (*cmp)(const void *, const void *, void *), void *thunk
#define QSORT_CMP(x, y) cmp((x), (y), thunk)
#include "qsort_body.h"

#define QSORT_NAME __bsd_qsort_r
#define QSORT_PARAMETERS                                                       \
  void *thunk, int (*cmp)(void *, const void *, const void *)
#define QSORT_CMP(x, y) cmp(thunk, (x), (y))
#include "qsort_body.h"
