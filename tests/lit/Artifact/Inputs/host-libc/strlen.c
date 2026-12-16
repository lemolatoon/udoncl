#include <stddef.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_strlen");

size_t strlen(const char *text) {
  size_t length = 0;
  while (text[length])
    ++length;
  return length;
}

static char buffer[4];

UDONCL_EXPORT int measure(int first) {
  buffer[0] = (char)first;
  buffer[1] = 'b';
  buffer[2] = 0;
  return (int)strlen(buffer);
}
