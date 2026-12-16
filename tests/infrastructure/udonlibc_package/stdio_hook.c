// The Host's own udonlibc_write and udonlibc_read: stdout and stderr fill a
// byte array, stdin reads a fixed text.
#include <udonlibc/stdio_hooks.h>
#include <udoncl/export.h>

static char sink[64];
static int sink_size;
static const char text[] = "first\nsecond\n";
static int text_offset;

int udonlibc_write(int fd, const void *buf, size_t n) {
  const char *bytes = buf;
  if (fd != 1 && fd != 2)
    return -1;
  int count = 0;
  while (count < (int)n && sink_size < (int)sizeof sink)
    sink[sink_size++] = bytes[count++];
  return count;
}

int udonlibc_read(int fd, void *buf, size_t n) {
  char *bytes = buf;
  if (fd != 0)
    return -1;
  int count = 0;
  while (count < (int)n && text[text_offset])
    bytes[count++] = text[text_offset++];
  return count;
}

UDONCL_EXPORT int sink_byte(int index) {
  return index < sink_size ? (unsigned char)sink[index] : -1;
}
