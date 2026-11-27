# What UdonLibC compiles: the vendored Picolibc sources (third_party/picolibc)
# and the configuration they are compiled with. libraries/udonlibc builds them
# into the Host link library; the native UdonLibC tests compile the same
# sources with the same configuration.

# Picolibc sources, relative to third_party/picolibc.
set(UDONLIBC_PICOLIBC_SOURCES
  # <ctype.h>: ASCII classification in the C locale (_PICOLIBC_CTYPE_SMALL).
  # The header also defines them as extern inline functions, so Host calls
  # are inlined; the library definitions serve calls that are not.
  libc/ctype/isalnum.c
  libc/ctype/isalpha.c
  libc/ctype/isblank.c
  libc/ctype/iscntrl.c
  libc/ctype/isdigit.c
  libc/ctype/isgraph.c
  libc/ctype/islower.c
  libc/ctype/isprint.c
  libc/ctype/ispunct.c
  libc/ctype/isspace.c
  libc/ctype/isupper.c
  libc/ctype/isxdigit.c
  libc/ctype/tolower.c
  libc/ctype/toupper.c
  # <string.h>
  libc/string/memchr.c
  libc/string/memcmp.c
  libc/string/memcpy.c
  libc/string/memmove.c
  libc/string/memset.c
  libc/string/strcat.c
  libc/string/strchr.c
  libc/string/strcmp.c
  libc/string/strcpy.c
  libc/string/strcspn.c
  libc/string/strlen.c
  libc/string/strncat.c
  libc/string/strncmp.c
  libc/string/strncpy.c
  libc/string/strnlen.c
  libc/string/strpbrk.c
  libc/string/strrchr.c
  libc/string/strspn.c
  libc/string/strstr.c
  libc/string/strtok_r.c)

# The public headers: the UdonLibC configuration (picolibc.h) and Picolibc's
# headers, relative to the repository root. Consumers that link
# UdonLibC::libc compile their Host C with them.
set(UDONLIBC_INCLUDE_DIRECTORIES
  libraries/udonlibc/include
  third_party/picolibc/libc/include)

# Private headers of the Picolibc sources (locale_private.h), relative to
# third_party/picolibc. Only the library is compiled with them.
set(UDONLIBC_PICOLIBC_PRIVATE_INCLUDE_DIRECTORIES
  libc/locale)

# Compile definitions of the library and its consumers. machine/ieeefp.h
# needs the float byte order before it includes picolibc.h, and the SPIR
# target does not predefine __FLOAT_WORD_ORDER__.
set(UDONLIBC_COMPILE_DEFINITIONS
  __IEEE_LITTLE_ENDIAN)
