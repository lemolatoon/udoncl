// Included before each nano-malloc source of Picolibc (src/malloc/*.c).
//
// Where <sys/cdefs.h> defines __strong_reference, nano-malloc defines free
// as an alias of __malloc_free (and cfree, and __malloc_malloc of malloc).
// LinkHostLibraries does not link LLVM aliases, so __strong_reference is
// removed after <sys/cdefs.h> has defined it: local-malloc.h then names the
// functions free and malloc directly, and free.c defines cfree as a call of
// free.
//
// local-malloc.h defines _DEFAULT_SOURCE before its includes so that
// <unistd.h> declares sbrk; it must be defined here too, because
// <sys/cdefs.h> fixes the visible features when it is first included.
#ifndef UDONLIBC_MALLOC_ALIAS_H
#define UDONLIBC_MALLOC_ALIAS_H

#define _DEFAULT_SOURCE
#include <sys/cdefs.h>
#undef __strong_reference

// nano-malloc tests the free bit of a chunk size with
// `bool _is_free(c) { return *_size_ref(c) & 1; }`, which Clang folds into
// `trunc i32 to i1`; the Udon scalar lowering truncates only i64 to i32 and
// i32 to i8 or i16 ("unsupported integer truncation"). Its bool values are
// therefore ints here: <stdbool.h> is included first, so the include in
// local-malloc.h keeps this bool, and true and false stay 1 and 0.
#include <stdbool.h>
#undef bool
#define bool int

#endif
