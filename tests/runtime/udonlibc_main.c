// Runs the native UdonLibC behavior tests (tests/build/udonlibc_native.py).
// This file uses the native C library; the tests use only UdonLibC.
#include <stdio.h>

typedef void udonlibc_test_failure(int line, const char *expression);

int udonlibc_string_tests(udonlibc_test_failure *failure);

static void report(int line, const char *expression) {
  fprintf(stderr, "udonlibc_string.c:%d: CHECK failed: %s\n", line, expression);
}

int main(void) {
  int failures = udonlibc_string_tests(report);
  if (failures) {
    fprintf(stderr, "udonlibc_string: %d checks failed\n", failures);
    return 1;
  }
  puts("udonlibc_string=passed");
  return 0;
}
