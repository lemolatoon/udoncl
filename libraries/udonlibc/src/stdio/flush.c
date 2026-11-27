// The default udonlibc_flush: UdonLibC buffers nothing, and a backend that
// writes every byte at once has nothing to flush. It is weak, so the
// definition of a backend that buffers, or of the Host, replaces it: udonclc
// links a library definition only for a reference the program does not
// define, and a native linker prefers the strong definition.
#include <udonlibc/stdio_hooks.h>

__attribute__((weak)) int udonlibc_flush(int fd) {
  (void)fd;
  return 0;
}
