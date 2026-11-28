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

// The body of one qsort function of qsort.c, step by step that of Picolibc's
// libc/search/qsort.c without its recursive call. The including source
// defines SWAP, VECSWAP and QSORT_STACK_LEVELS, and for each function:
//
// - QSORT_NAME: its name;
// - QSORT_PARAMETERS: its parameters after the element size, the comparator
//   `cmp` and the `thunk` of the qsort_r forms;
// - QSORT_CMP(x, y): the comparison of the elements at x and y.
//
// No include guard: this file is a template, and it undefines the three
// macros at its end.

// The median of the elements at a, b and c, stored in `result`.
#define QSORT_MED3(result, a, b, c)                                            \
  do {                                                                         \
    char *med3_a = (a), *med3_b = (b), *med3_c = (c);                          \
    (result) =                                                                 \
        QSORT_CMP(med3_a, med3_b) < 0                                          \
            ? (QSORT_CMP(med3_b, med3_c) < 0                                   \
                   ? med3_b                                                    \
                   : (QSORT_CMP(med3_a, med3_c) < 0 ? med3_c : med3_a))        \
            : (QSORT_CMP(med3_b, med3_c) > 0                                   \
                   ? med3_b                                                    \
                   : (QSORT_CMP(med3_a, med3_c) < 0 ? med3_a : med3_c));       \
  } while (0)

#define QSORT_MIN(a, b) ((a) < (b) ? (a) : (b))

UDONCL_NOINLINE void QSORT_NAME(void *a, size_t n, size_t es,
                                QSORT_PARAMETERS) {
  char *pa, *pb, *pc, *pd, *pl, *pm, *pn;
  size_t d, r;
  int cmp_result;
  int swap_cnt;
  int swap_type = SWAP_TYPE(a, es);
  // The larger parts that remain to be sorted. A part is pushed only when
  // the smaller part, which is sorted first, has two elements or more; the
  // smaller part holds at most half of the elements, so each level holds
  // less than half of the elements of the level below it, and the depth
  // stays below log2(n) < QSORT_STACK_LEVELS.
  size_t recursion_level = 0;
  struct {
    void *a;
    size_t n;
  } parameter_stack[QSORT_STACK_LEVELS];

loop:
  swap_cnt = 0;
  if (n < 7) {
    // Short arrays are insertion sorted.
    for (pm = (char *)a + es; pm < (char *)a + n * es; pm += es)
      for (pl = pm; pl > (char *)a && QSORT_CMP(pl - es, pl) > 0; pl -= es)
        SWAP(pl, pl - es);
    goto pop;
  }

  // Select a pivot element, move it to the left.
  pm = (char *)a + (n / 2) * es;
  if (n > 7) {
    pl = a;
    pn = (char *)a + (n - 1) * es;
    if (n > 40) {
      d = (n / 8) * es;
      QSORT_MED3(pl, pl, pl + d, pl + 2 * d);
      QSORT_MED3(pm, pm - d, pm, pm + d);
      QSORT_MED3(pn, pn - 2 * d, pn - d, pn);
    }
    QSORT_MED3(pm, pl, pm, pn);
  }
  SWAP(a, pm);

  // Sort the array relative the pivot in four ranges as follows:
  // { elems == pivot, elems < pivot, elems > pivot, elems == pivot }
  pa = pb = (char *)a + es;
  pc = pd = (char *)a + (n - 1) * es;
  for (;;) {
    // Scan left to right stopping at first element > pivot.
    while (pb <= pc && (cmp_result = QSORT_CMP(pb, a)) <= 0) {
      // Move elements == pivot to the left (to pa).
      if (cmp_result == 0) {
        swap_cnt = 1;
        SWAP(pa, pb);
        pa += es;
      }
      pb += es;
    }
    // Scan right to left stopping at first element < pivot.
    while (pb <= pc && (cmp_result = QSORT_CMP(pc, a)) >= 0) {
      // Move elements == pivot to the right (to pd).
      if (cmp_result == 0) {
        swap_cnt = 1;
        SWAP(pc, pd);
        pd -= es;
      }
      pc -= es;
    }
    if (pb > pc)
      break;
    // The scan has found two elements to swap with each other.
    SWAP(pb, pc);
    swap_cnt = 1;
    pb += es;
    pc -= es;
  }
  if (swap_cnt == 0) { // Switch to insertion sort.
    for (pm = (char *)a + es; pm < (char *)a + n * es; pm += es)
      for (pl = pm; pl > (char *)a && QSORT_CMP(pl - es, pl) > 0; pl -= es)
        SWAP(pl, pl - es);
    goto pop;
  }

  // Rearrange the array in three parts sorted like this:
  // { elements < pivot, elements == pivot, elements > pivot }
  pn = (char *)a + n * es;
  r = QSORT_MIN((size_t)(pa - (char *)a), (size_t)(pb - pa));
  VECSWAP(a, pb - r, r);
  r = QSORT_MIN((size_t)(pd - pc), (size_t)(pn - pd) - es);
  VECSWAP(pb, pn - r, r);
  d = pb - pa; // d = Size of left part.
  r = pd - pc; // r = Size of right part.
  pn -= r;     // pn = Base of right part.

  // Check which of the left and right parts are larger.
  // Set (a, n)  to (base, size) of the larger part.
  // Set (pa, r) to (base, size) of the smaller part.
  if (r > d) { // Right part is the larger part.
    pa = a;
    a = pn;
    n = r;
    r = d;
  } else { // Left part is the larger part, or both are equal.
    pa = pn;
    n = d;
  }

  // The left and right parts each need further sorting if they contain two
  // elements or more. If both need sorting, the larger part is pushed on
  // the parameter stack and the smaller part is sorted first.
  if (r > es) { // Smaller part > 1 element. Both parts need sorting.
    parameter_stack[recursion_level].a = a;
    parameter_stack[recursion_level].n = n / es;
    recursion_level++;
    a = pa;
    n = r / es;
    goto loop;
  }
  if (n > es) { // The larger part needs sorting. Iterate to sort.
    n = n / es;
    goto loop;
  }
  // Both left and right parts are one element or less - level done.
pop:
  if (recursion_level != 0) {
    recursion_level--;
    a = parameter_stack[recursion_level].a;
    n = parameter_stack[recursion_level].n;
    goto loop;
  }
}

#undef QSORT_MIN
#undef QSORT_MED3
#undef QSORT_NAME
#undef QSORT_PARAMETERS
#undef QSORT_CMP
