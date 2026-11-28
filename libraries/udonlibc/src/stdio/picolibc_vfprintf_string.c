// __udonlibc_string_vfprintf: Picolibc's vfprintf.c, unmodified, as a second
// copy of the default double variant whose output is __udonlibc_put_string,
// the string sink alone (picolibc_printf.h). snprintf and sprintf use it, so
// a Host that formats only into strings links no stdio hook. The function is
// renamed after the headers, which declare vfprintf. vfprintf.c also defines
// PRINTF_NAME as a call of vfprintf (the copy for every sink); nothing calls
// it, so it is never linked.
#include "picolibc_printf.h"

#define PRINTF_VARIANT __IO_VARIANT_DOUBLE
#define PRINTF_NAME __udonlibc_string_d_vfprintf
#define vfprintf __udonlibc_string_vfprintf
#define my_putc(c, stream)                                                     \
  UDONLIBC_PRINTF_PUTC(__udonlibc_put_string, c, stream)

UDONLIBC_PRINTF_ENGINE(vfprintf);

#include "vfprintf.c"
