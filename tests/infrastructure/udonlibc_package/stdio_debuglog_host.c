// <stdio.h> over the Debug.Log backend (UdonLibC::stdio_debuglog): each line
// of stdout is a Debug.Log message and each line of stderr a Debug.LogError
// message.
#include <stdio.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_stdio_debuglog");

// Logs a line, a line with a three-byte UTF-8 sequence as an error, and the
// character `code` as a partial line that fflush logs.
UDONCL_EXPORT int greet(int code) {
  if (puts("hello, world") < 0)
    return -1;
  if (fputs("failed: \xe3\x81\x82\n", stderr) < 0)
    return -2;
  if (putchar(code) < 0)
    return -3;
  return fflush(stdout);
}
