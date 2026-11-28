// The printf family on the streams, over Picolibc's vfprintf
// (picolibc_vfprintf.c), whose output goes through __udonlibc_put and the
// stdio hooks.
#include <stdarg.h>

#include "stdio_private.h"

int UDONLIBC_PRINTF_FUNCTION(vprintf)(const char *restrict format, va_list ap) {
  return vfprintf(stdout, format, ap);
}

int UDONLIBC_PRINTF_FUNCTION(printf)(const char *restrict format, ...) {
  va_list ap;
  va_start(ap, format);
  int result = vfprintf(stdout, format, ap);
  va_end(ap);
  return result;
}

int UDONLIBC_PRINTF_FUNCTION(fprintf)(FILE *restrict stream,
                                      const char *restrict format, ...) {
  va_list ap;
  va_start(ap, format);
  int result = vfprintf(stream, format, ap);
  va_end(ap);
  return result;
}
