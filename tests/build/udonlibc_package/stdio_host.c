// <stdio.h> over the link-time I/O hooks udonlibc_write and udonlibc_read,
// which another Host source or a bundled backend defines.
#include <stdio.h>
#include <string.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_stdio");

static char line[32];

// Writes a line to stdout and the first `count` bytes of it to stderr, then
// the end of the line to stdout, and flushes stdout.
UDONCL_EXPORT int print(int first, int count) {
  strncpy(line, "hello, world", sizeof line);
  line[0] = (char)first;
  int status = puts(line);
  if (fwrite(line, 1, (size_t)count, stderr) != (size_t)count)
    return -1;
  if (status < 0 || fputs(line + 7, stdout) < 0)
    return -2;
  return fflush(stdout);
}

// Reads a line from stdin and echoes it to stdout. Returns its length, or -1
// at the end of the input.
UDONCL_EXPORT int echo(void) {
  if (!fgets(line, sizeof line, stdin)) {
    clearerr(stdin);
    return -1;
  }
  return fputs(line, stdout) < 0 ? -2 : (int)strlen(line);
}
