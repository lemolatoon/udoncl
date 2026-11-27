// Calls <stdio.h> without a provider of the I/O hooks: no bundled backend is
// linked and the Host does not define udonlibc_write.
#include <stdio.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_stdio_missing");

UDONCL_EXPORT int greet(int c) { return putchar(c); }
