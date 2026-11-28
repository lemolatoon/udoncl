// __i_vfprintf: Picolibc's integer-only printf variant (vfiprintf.c, which
// compiles vfprintf.c unmodified with __IO_VARIANT_INTEGER), over
// __udonlibc_put like vfprintf (picolibc_printf.h). It has no float engine
// (%e %f %g %a consume their double and print "*float*") and no positional
// arguments. <stdio.h> names it vfprintf under UDONLIBC_PRINTF_INT.
#include "picolibc_printf.h"

#define my_putc(c, stream) UDONLIBC_PRINTF_PUTC(__udonlibc_put, c, stream)

UDONLIBC_PRINTF_ENGINE(__i_vfprintf);

#include "vfiprintf.c"
