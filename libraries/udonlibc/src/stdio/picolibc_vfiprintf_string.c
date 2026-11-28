// __udonlibc_string_i_vfprintf: Picolibc's vfprintf.c, unmodified, as the
// integer-only variant whose output is the string sink alone
// (__udonlibc_put_string, picolibc_printf.h), for the snprintf and sprintf
// of UDONLIBC_PRINTF_INT. A variant other than the default one takes the
// name PRINTF_NAME.
#include "picolibc_printf.h"

#define PRINTF_VARIANT __IO_VARIANT_INTEGER
#define PRINTF_NAME __udonlibc_string_i_vfprintf
#define my_putc(c, stream)                                                     \
  UDONLIBC_PRINTF_PUTC(__udonlibc_put_string, c, stream)

UDONLIBC_PRINTF_ENGINE(__udonlibc_string_i_vfprintf);

#include "vfprintf.c"
