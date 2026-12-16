// Runs the native UdonHostUtils behavior tests
// (tests/infrastructure/udonhostutils_native.py).
#include <stdio.h>

typedef void udonhostutils_test_failure(const char *file, int line,
                                        const char *expression);

int udonhostutils_utf_tests(udonhostutils_test_failure *failure);
int udonhostutils_array_tests(udonhostutils_test_failure *failure);
int udonhostutils_sort_tests(udonhostutils_test_failure *failure);

static void report(const char *file, int line, const char *expression) {
  fprintf(stderr, "%s:%d: CHECK failed: %s\n", file, line, expression);
}

static const struct {
  const char *name;
  int (*run)(udonhostutils_test_failure *failure);
} modules[] = {
    {"utf", udonhostutils_utf_tests},
    {"array", udonhostutils_array_tests},
    {"sort", udonhostutils_sort_tests},
};

int main(void) {
  int failed = 0;
  for (size_t index = 0; index < sizeof modules / sizeof modules[0]; ++index) {
    int failures = modules[index].run(report);
    if (failures) {
      fprintf(stderr, "udonhostutils_%s: %d checks failed\n",
              modules[index].name, failures);
      failed = 1;
    } else {
      printf("udonhostutils_%s=passed\n", modules[index].name);
    }
  }
  return failed;
}
