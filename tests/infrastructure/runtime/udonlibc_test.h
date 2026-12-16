// The CHECK macro of the native UdonLibC behavior tests
// (tests/infrastructure/udonlibc_native.py). Each test file defines
// udonlibc_<module>_tests, which udonlibc_main.c runs.
#ifndef UDONLIBC_TEST_H
#define UDONLIBC_TEST_H

typedef void udonlibc_test_failure(const char *file, int line,
                                   const char *expression);

static udonlibc_test_failure *report;
static int failures;

#define CHECK(condition)                                                       \
  ((condition) ? (void)0                                                       \
               : (++failures, report(__FILE_NAME__, __LINE__, #condition)))

#endif
