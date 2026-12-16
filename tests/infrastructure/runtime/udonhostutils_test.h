// The CHECK macro of the native UdonHostUtils behavior tests
// (tests/infrastructure/udonhostutils_native.py). Each test file defines
// udonhostutils_<module>_tests, which udonhostutils_main.c runs.
#ifndef UDONHOSTUTILS_TEST_H
#define UDONHOSTUTILS_TEST_H

typedef void udonhostutils_test_failure(const char *file, int line,
                                        const char *expression);

static udonhostutils_test_failure *report;
static int failures;

#define CHECK(condition)                                                       \
  ((condition) ? (void)0                                                       \
               : (++failures, report(__FILE_NAME__, __LINE__, #condition)))

#endif
