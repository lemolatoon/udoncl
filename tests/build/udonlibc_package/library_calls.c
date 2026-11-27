// Calls the UdonLibC library definitions of functions that the UdonLibC
// headers define inline: without the header, the calls are not inlined, and
// udonclc links and lowers the library definitions.
#include <udoncl/export.h>

int isalnum(int);
int isalpha(int);
int isblank(int);
int iscntrl(int);
int isdigit(int);
int isgraph(int);
int islower(int);
int isprint(int);
int ispunct(int);
int isspace(int);
int isupper(int);
int isxdigit(int);
int tolower(int);
int toupper(int);

UDONCL_EXPORT int library_classify(int c) {
  return !!isalnum(c) | !!isalpha(c) << 1 | !!isblank(c) << 2 |
         !!iscntrl(c) << 3 | !!isdigit(c) << 4 | !!isgraph(c) << 5 |
         !!islower(c) << 6 | !!isprint(c) << 7 | !!ispunct(c) << 8 |
         !!isspace(c) << 9 | !!isupper(c) << 10 | !!isxdigit(c) << 11;
}

UDONCL_EXPORT int library_convert(int c, int upper) {
  return upper ? toupper(c) : tolower(c);
}
