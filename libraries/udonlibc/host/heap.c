// The arena of malloc (UdonLibC::heap): sbrk over a static array of
// UDONLIBC_HEAP_BYTES bytes (default 65536).
//
// nano-malloc (Picolibc's malloc, free, calloc and realloc in the link
// library udonlibc.mlirbc) asks sbrk for memory. The link library is built
// once, but every Host chooses the size of its arena, so this source is Host
// C: UdonLibC::heap carries it, it joins the Host unit of the Unity library
// that links UdonLibC::heap, and the Host's compile definitions apply to it.
// The arena is part of the raw heap of every Host that links UdonLibC::heap,
// also when the Host never calls malloc: udonclc removes the unused sbrk but
// keeps an unreferenced Host global.
//
// sbrk only grows the arena. When the arena cannot hold `increment` more
// bytes it sets errno to ENOMEM and returns (void *)-1, and malloc returns
// NULL with errno ENOMEM.
#include <errno.h>
#include <stddef.h>
#include <stdint.h>

#ifndef UDONLIBC_HEAP_BYTES
#define UDONLIBC_HEAP_BYTES 65536
#endif

_Static_assert(UDONLIBC_HEAP_BYTES > 0 && UDONLIBC_HEAP_BYTES <= INT32_MAX,
               "UDONLIBC_HEAP_BYTES must be a positive 32-bit size");

void *sbrk(ptrdiff_t increment);

static _Alignas(max_align_t) unsigned char arena[UDONLIBC_HEAP_BYTES];
static size_t arena_used;

void *sbrk(ptrdiff_t increment) {
  if (increment < 0 || (size_t)increment > sizeof arena - arena_used) {
    errno = ENOMEM;
    return (void *)-1;
  }
  void *start = arena + arena_used;
  arena_used += (size_t)increment;
  return start;
}
