// vfprintf: Picolibc's vfprintf.c, unmodified, as the default double
// variant (picolibc_printf.h). It has every conversion except %n and wide
// characters, positional arguments, and %e %f %g %a through the non-exact
// dtoa_engine and the dtox_engine. Its output is __udonlibc_put, which
// writes to the sink of the FILE: a stream through the stdio hooks, or a
// string. vfprintf.c also defines __d_vfprintf as a call of vfprintf.
#include "picolibc_printf.h"

#define my_putc(c, stream) UDONLIBC_PRINTF_PUTC(__udonlibc_put, c, stream)

UDONLIBC_PRINTF_ENGINE(vfprintf);

#include "vfprintf.c"
