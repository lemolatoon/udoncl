// The integer-only printf family (UdonLibC::printf_int): printf.c and
// snprintf.c compiled again with UDONLIBC_PRINTF_INT, under which <stdio.h>
// gives every function of the family the name __i_<name>. They call
// __i_vfprintf and __udonlibc_string_i_vfprintf, Picolibc's integer
// variant, so a Host that selects it links no float engine.
#define UDONLIBC_PRINTF_INT 1

#include "printf.c"
#include "snprintf.c"
