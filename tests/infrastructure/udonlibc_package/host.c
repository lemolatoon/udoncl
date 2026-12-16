// strnlen and strtok_r are POSIX.
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <string.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_string");

static char text[64];
static char other[64];
static char separators[2];

// Writes a NUL-terminated copy of the first `count` letters of "hello,
// world" with `first` as its first character.
static void fill(int first, int count) {
  strncpy(text, "hello, world", sizeof text);
  text[count] = 0;
  text[0] = (char)first;
}

UDONCL_EXPORT int measure(int first, int count) {
  fill(first, count);
  return (int)strlen(text) * 100 + (int)strnlen(text, 4);
}

UDONCL_EXPORT int compare(int first, int count) {
  fill(first, 12);
  strcpy(other, "hello");
  strcat(other, ", world");
  return strcmp(text, other) * 10 + strncmp(text, other, (size_t)count);
}

UDONCL_EXPORT int search(int first, int needle) {
  fill(first, 12);
  char *letter = strchr(text, needle);
  char *word = strstr(text, "wor");
  char *byte = memchr(text, needle, 12);
  return (letter ? (int)(letter - text) : -1) * 10000 +
         (word ? (int)(word - text) : -1) * 100 +
         (byte ? (int)(byte - text) : -1) + (int)strspn(text, "hel") * 1000000;
}

UDONCL_EXPORT int tokens(int separator, int count) {
  char *state;
  int total = 0;
  fill('h', 12);
  memset(other, 0, sizeof other);
  memcpy(other, text, 12);
  // Clang emits memmove as llvm.memmove, which becomes a call of the
  // library memmove.
  memmove(other + 1, other, (size_t)count);
  separators[0] = (char)separator;
  for (char *token = strtok_r(other, separators, &state); token;
       token = strtok_r(0, separators, &state))
    total = total * 10 + (int)strlen(token);
  return total;
}

// <ctype.h> defines the functions as extern inline functions, so the calls
// are inlined and no library definition is linked.
UDONCL_EXPORT int classify(int c) {
  return !!isalnum(c) | !!isalpha(c) << 1 | !!isblank(c) << 2 |
         !!iscntrl(c) << 3 | !!isdigit(c) << 4 | !!isgraph(c) << 5 |
         !!islower(c) << 6 | !!isprint(c) << 7 | !!ispunct(c) << 8 |
         !!isspace(c) << 9 | !!isupper(c) << 10 | !!isxdigit(c) << 11;
}

UDONCL_EXPORT int convert(int c, int upper) {
  return upper ? toupper(c) : tolower(c);
}
