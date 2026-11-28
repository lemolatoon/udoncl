// bsearch: Picolibc's libc/search/bsearch.c, unmodified, declared
// UDONCL_NOINLINE first like the qsort functions (qsort.c): udonclc gives a
// call with a constant comparator its own copy whose comparisons are direct
// calls, and a comparator chosen at run time is called through the
// dispatcher of its signature. The search is iterative.
#include <stdlib.h>
#include <udoncl/export.h>

UDONCL_NOINLINE void *bsearch(const void *key, const void *base, size_t nmemb,
                              size_t size, __compar_fn_t compar);

#include "bsearch.c"
