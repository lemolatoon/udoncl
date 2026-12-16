#include <stddef.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_emitted");

size_t strlen(const char *);
float floor_scaled(float, float);

static char text[4];

UDONCL_EXPORT int measure(int first) {
  text[0] = (char)first;
  text[1] = 'x';
  text[2] = 0;
  return (int)strlen(text);
}

UDONCL_EXPORT float scaled(float value) { return floor_scaled(value, 2.0f); }

// Clang emits memmove as llvm.memmove, which udonclc raises natively: the
// library memmove is not called.
void *memmove(void *, const void *, size_t);

UDONCL_EXPORT int shift(int count) {
  text[0] = 'a';
  text[1] = 'b';
  memmove(text + 1, text, (size_t)count);
  return text[count];
}
