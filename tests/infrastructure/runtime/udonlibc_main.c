// Runs the native UdonLibC behavior tests
// (tests/infrastructure/udonlibc_native.py). This file uses the native C
// library; the tests use only UdonLibC.
#include <stdio.h>

typedef void udonlibc_test_failure(const char *file, int line,
                                   const char *expression);

int udonlibc_string_tests(udonlibc_test_failure *failure);
int udonlibc_ctype_tests(udonlibc_test_failure *failure);
int udonlibc_stdlib_tests(udonlibc_test_failure *failure);
int udonlibc_math_tests(udonlibc_test_failure *failure);
int udonlibc_stdio_tests(udonlibc_test_failure *failure);
int udonlibc_malloc_tests(udonlibc_test_failure *failure);
int udonlibc_printf_tests(udonlibc_test_failure *failure);
int udonlibc_printf_int_tests(udonlibc_test_failure *failure);
int udonlibc_print_tests(udonlibc_test_failure *failure);
int udonlibc_sort_tests(udonlibc_test_failure *failure);
int udonlibc_stdio_buffer_tests(udonlibc_test_failure *failure);
int udonlibc_stdio_debuglog_tests(udonlibc_test_failure *failure);

static void report(const char *file, int line, const char *expression) {
  fprintf(stderr, "%s:%d: CHECK failed: %s\n", file, line, expression);
}

static const struct {
  const char *name;
  int (*run)(udonlibc_test_failure *failure);
} modules[] = {
#ifdef UDONLIBC_STDIO_BUFFER_MAIN
    // A separate executable: the stdio buffer backend defines udonlibc_write
    // and udonlibc_read, which udonlibc_stdio.c also defines.
    {"stdio_buffer", udonlibc_stdio_buffer_tests},
#elif defined(UDONLIBC_STDIO_DEBUGLOG_MAIN)
    // The Debug.Log backend defines the hooks too.
    {"stdio_debuglog", udonlibc_stdio_debuglog_tests},
#else
    {"string", udonlibc_string_tests},
    {"ctype", udonlibc_ctype_tests},
    {"stdlib", udonlibc_stdlib_tests},
    {"math", udonlibc_math_tests},
    {"stdio", udonlibc_stdio_tests},
    {"malloc", udonlibc_malloc_tests},
    {"printf", udonlibc_printf_tests},
    {"printf_int", udonlibc_printf_int_tests},
    {"print", udonlibc_print_tests},
    {"sort", udonlibc_sort_tests},
#endif
};

int main(void) {
  int failed = 0;
  for (size_t index = 0; index < sizeof modules / sizeof modules[0]; ++index) {
    int failures = modules[index].run(report);
    if (failures) {
      fprintf(stderr, "udonlibc_%s: %d checks failed\n", modules[index].name,
              failures);
      failed = 1;
    } else {
      printf("udonlibc_%s=passed\n", modules[index].name);
    }
  }
  return failed;
}
