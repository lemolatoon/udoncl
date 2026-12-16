#include <stddef.h>

size_t strlen(const char *text) {
  const char *end = text;
  while (*end)
    ++end;
  return (size_t)(end - text);
}

float floor_scaled(float value, float scale) {
  return __builtin_floorf(value * scale);
}

int unused_library_function(int value) { return value * 3; }

void *memmove(void *destination, const void *source, size_t size) {
  unsigned char *to = destination;
  const unsigned char *from = source;
  if (to < from)
    for (size_t index = 0; index < size; ++index)
      to[index] = from[index];
  else
    while (size--)
      to[size] = from[size];
  return destination;
}
