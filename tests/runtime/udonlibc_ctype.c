// Behavior of the UdonLibC <ctype.h> functions in the C locale (ASCII).
// <ctype.h> defines them as extern inline functions (_PICOLIBC_CTYPE_SMALL),
// so direct calls use the header code and calls through a pointer use the
// library definitions; both are checked for EOF and every unsigned char.

#include <ctype.h>

#include "udonlibc_test.h"

typedef int ctype_function(int);

// EOF of <stdio.h>.
enum { end_of_file = -1 };

// The classification of an ASCII character by the C standard (7.4.1),
// written independently of the Picolibc code.
static int in(int c, const char *set) {
  for (; *set; ++set)
    if (*set == c)
      return 1;
  return 0;
}

static const char upper[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
static const char lower[] = "abcdefghijklmnopqrstuvwxyz";
static const char digit[] = "0123456789";
static const char punct[] = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

static int expect_isupper(int c) { return c > 0 && in(c, upper); }
static int expect_islower(int c) { return c > 0 && in(c, lower); }
static int expect_isdigit(int c) { return c > 0 && in(c, digit); }
static int expect_isalpha(int c) {
  return expect_isupper(c) || expect_islower(c);
}
static int expect_isalnum(int c) {
  return expect_isalpha(c) || expect_isdigit(c);
}
static int expect_isxdigit(int c) {
  return expect_isdigit(c) || (c > 0 && in(c, "abcdefABCDEF"));
}
static int expect_ispunct(int c) { return c > 0 && in(c, punct); }
static int expect_isgraph(int c) {
  return expect_isalnum(c) || expect_ispunct(c);
}
static int expect_isprint(int c) { return expect_isgraph(c) || c == ' '; }
static int expect_isspace(int c) { return c > 0 && in(c, " \t\n\v\f\r"); }
static int expect_isblank(int c) { return c == ' ' || c == '\t'; }
static int expect_iscntrl(int c) { return (c >= 0 && c < 0x20) || c == 0x7f; }

static int truth(int value) { return value != 0; }

// The library definitions, called through pointers the compiler cannot see
// through.
static ctype_function *volatile library_isalnum = isalnum;
static ctype_function *volatile library_isalpha = isalpha;
static ctype_function *volatile library_isblank = isblank;
static ctype_function *volatile library_iscntrl = iscntrl;
static ctype_function *volatile library_isdigit = isdigit;
static ctype_function *volatile library_isgraph = isgraph;
static ctype_function *volatile library_islower = islower;
static ctype_function *volatile library_isprint = isprint;
static ctype_function *volatile library_ispunct = ispunct;
static ctype_function *volatile library_isspace = isspace;
static ctype_function *volatile library_isupper = isupper;
static ctype_function *volatile library_isxdigit = isxdigit;
static ctype_function *volatile library_tolower = tolower;
static ctype_function *volatile library_toupper = toupper;

#define CHECK_CLASS(name, c)                                                   \
  do {                                                                         \
    CHECK(truth(name(c)) == expect_##name(c));                                 \
    CHECK(truth(library_##name(c)) == expect_##name(c));                       \
  } while (0)

static void classification(void) {
  for (int c = end_of_file; c <= 0xff; ++c) {
    // In the C locale only the ASCII characters belong to a class.
    CHECK_CLASS(isalnum, c);
    CHECK_CLASS(isalpha, c);
    CHECK_CLASS(isblank, c);
    CHECK_CLASS(iscntrl, c);
    CHECK_CLASS(isdigit, c);
    CHECK_CLASS(isgraph, c);
    CHECK_CLASS(islower, c);
    CHECK_CLASS(isprint, c);
    CHECK_CLASS(ispunct, c);
    CHECK_CLASS(isspace, c);
    CHECK_CLASS(isupper, c);
    CHECK_CLASS(isxdigit, c);
  }
}

static void case_conversion(void) {
  for (int c = end_of_file; c <= 0xff; ++c) {
    int lowered = expect_isupper(c) ? c - 'A' + 'a' : c;
    int raised = expect_islower(c) ? c - 'a' + 'A' : c;
    CHECK(tolower(c) == lowered);
    CHECK(library_tolower(c) == lowered);
    CHECK(toupper(c) == raised);
    CHECK(library_toupper(c) == raised);
  }
  CHECK(tolower('Q') == 'q' && toupper('q') == 'Q');
  CHECK(tolower('[') == '[' && toupper('{') == '{');
}

int udonlibc_ctype_tests(udonlibc_test_failure *failure) {
  report = failure;
  failures = 0;
  classification();
  case_conversion();
  return failures;
}
