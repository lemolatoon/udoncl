// snprintf of one integer: the default printf variant (UdonLibC::libc) or
// the integer variant (UdonLibC::printf_int), which names it __i_snprintf.
// Formatting into a string needs no stdio hook.
#include <stdio.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_printf");

static char text[32];

UDONCL_EXPORT int FormatNumber(int x) {
  return snprintf(text, sizeof text, "%d", x);
}

UDONCL_EXPORT int TextByte(int index) {
  return (unsigned char)text[index & 31];
}
