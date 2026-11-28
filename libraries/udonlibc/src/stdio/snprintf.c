// The printf family into strings, over the copy of Picolibc's vfprintf that
// writes to a string sink, so no stdio hook is linked. vfprintf counts every
// byte, so the result is the length of the whole output even when the
// buffer holds only part of it.
#include <stdarg.h>
#include <stdint.h>

#include "stdio_private.h"

int vsnprintf(char *restrict s, size_t n, const char *restrict format,
              va_list ap) {
  FILE string = UDONLIBC_STRING_FILE(s, n);
  int result = __udonlibc_string_vfprintf(&string, format, ap);
  if (n)
    *string.pos = 0;
  return result;
}

int snprintf(char *restrict s, size_t n, const char *restrict format, ...) {
  va_list ap;
  va_start(ap, format);
  int result = vsnprintf(s, n, format, ap);
  va_end(ap);
  return result;
}

// sprintf has no bound: the string holds every byte but the terminator of
// the largest object.
int vsprintf(char *restrict s, const char *restrict format, va_list ap) {
  return vsnprintf(s, SIZE_MAX, format, ap);
}

int sprintf(char *restrict s, const char *restrict format, ...) {
  va_list ap;
  va_start(ap, format);
  int result = vsprintf(s, format, ap);
  va_end(ap);
  return result;
}
