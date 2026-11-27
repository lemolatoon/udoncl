// Behavior of the UdonLibC <string.h> functions. tests/build/udonlibc_native.py
// compiles this file and the UdonLibC Picolibc sources natively with the
// UdonLibC headers and configuration only (no system headers), and renames
// every library symbol to udonlibc_<name> (udonlibc_rename.h) so the native C
// library is not replaced.

// strnlen and strtok_r are POSIX.
#define _POSIX_C_SOURCE 200809L
#include <string.h>

typedef void udonlibc_test_failure(int line, const char *expression);

static udonlibc_test_failure *report;
static int failures;

#define CHECK(condition)                                                       \
  ((condition) ? (void)0 : (++failures, report(__LINE__, #condition)))

static int sign(int value) { return (value > 0) - (value < 0); }

static void memory_functions(void) {
  unsigned char bytes[16];
  unsigned char copy[16];

  CHECK(memset(bytes, 0x1ab, sizeof bytes) == bytes);
  for (size_t index = 0; index < sizeof bytes; ++index)
    CHECK(bytes[index] == 0xab);
  CHECK(memset(bytes, 0, 0) == bytes && bytes[0] == 0xab);

  for (size_t index = 0; index < sizeof bytes; ++index)
    bytes[index] = (unsigned char)index;
  CHECK(memcpy(copy, bytes, sizeof bytes) == copy);
  CHECK(memcmp(copy, bytes, sizeof bytes) == 0);
  CHECK(memcpy(copy, "x", 0) == copy && copy[0] == 0);

  // memmove copies overlapping ranges in both directions.
  CHECK(memmove(bytes + 1, bytes, 8) == bytes + 1);
  CHECK(bytes[0] == 0 && bytes[1] == 0 && bytes[2] == 1 && bytes[8] == 7 &&
        bytes[9] == 9);
  CHECK(memmove(bytes, bytes + 1, 8) == bytes);
  CHECK(bytes[0] == 0 && bytes[1] == 1 && bytes[7] == 7 && bytes[8] == 7);

  // memcmp compares unsigned bytes and stops after n.
  CHECK(memcmp("abc", "abd", 3) < 0);
  CHECK(memcmp("abd", "abc", 3) > 0);
  CHECK(memcmp("abc", "abd", 2) == 0);
  CHECK(memcmp("\x80", "\x01", 1) > 0);
  CHECK(memcmp("a", "b", 0) == 0);

  // memchr converts the value to unsigned char and looks at n bytes only.
  const char *text = "abc\0abc\xff";
  CHECK(memchr(text, 'c', 8) == text + 2);
  CHECK(memchr(text, 0, 8) == text + 3);
  CHECK(memchr(text, 0x1ff, 8) == text + 7);
  CHECK(memchr(text, 'c', 2) == NULL);
  CHECK(memchr(text, 'a', 0) == NULL);
}

static void copy_functions(void) {
  char buffer[16];

  CHECK(strcpy(buffer, "hello") == buffer);
  CHECK(memcmp(buffer, "hello", 6) == 0);
  CHECK(strcpy(buffer, "") == buffer && buffer[0] == 0);

  // strncpy pads with NUL and does not terminate a longer source.
  memset(buffer, 'x', sizeof buffer);
  CHECK(strncpy(buffer, "ab", 5) == buffer);
  CHECK(memcmp(buffer, "ab\0\0\0x", 6) == 0);
  memset(buffer, 'x', sizeof buffer);
  CHECK(strncpy(buffer, "abcdef", 3) == buffer);
  CHECK(memcmp(buffer, "abcx", 4) == 0);

  strcpy(buffer, "ab");
  CHECK(strcat(buffer, "cd") == buffer);
  CHECK(memcmp(buffer, "abcd", 5) == 0);
  CHECK(strcat(buffer, "") == buffer && strlen(buffer) == 4);

  // strncat appends at most n characters and always terminates.
  CHECK(strncat(buffer, "efgh", 2) == buffer);
  CHECK(memcmp(buffer, "abcdef", 7) == 0);
  CHECK(strncat(buffer, "gh", 5) == buffer);
  CHECK(memcmp(buffer, "abcdefgh", 9) == 0);
  CHECK(strncat(buffer, "ij", 0) == buffer && strlen(buffer) == 8);
}

static void length_and_comparison_functions(void) {
  CHECK(strlen("") == 0);
  CHECK(strlen("hello") == 5);
  CHECK(strlen("ab\0cd") == 2);
  CHECK(strnlen("hello", 3) == 3);
  CHECK(strnlen("hello", 10) == 5);
  CHECK(strnlen("hello", 0) == 0);

  CHECK(strcmp("abc", "abc") == 0);
  CHECK(sign(strcmp("abc", "abd")) == -1);
  CHECK(sign(strcmp("abd", "abc")) == 1);
  CHECK(sign(strcmp("ab", "abc")) == -1);
  CHECK(sign(strcmp("abc", "ab")) == 1);
  CHECK(sign(strcmp("\x80", "\x01")) == 1);
  CHECK(strcmp("", "") == 0);

  CHECK(strncmp("abc", "abd", 2) == 0);
  CHECK(sign(strncmp("abc", "abd", 3)) == -1);
  CHECK(strncmp("abc", "abc\0x", 5) == 0);
  CHECK(sign(strncmp("ab", "abc", 3)) == -1);
  CHECK(sign(strncmp("\xff", "a", 1)) == 1);
  CHECK(strncmp("a", "b", 0) == 0);
}

static void search_functions(void) {
  const char *text = "hello, world";

  CHECK(strchr(text, 'o') == text + 4);
  CHECK(strchr(text, 'z') == NULL);
  CHECK(strchr(text, 0) == text + 12);
  CHECK(strrchr(text, 'o') == text + 8);
  CHECK(strrchr(text, 'h') == text);
  CHECK(strrchr(text, 'z') == NULL);
  CHECK(strrchr(text, 0) == text + 12);

  CHECK(strstr(text, "world") == text + 7);
  CHECK(strstr(text, "") == text);
  CHECK(strstr(text, "worlds") == NULL);
  CHECK(strstr(text, "o, w") == text + 4);
  CHECK(strstr("aaaab", "aaab") != NULL &&
        strcmp(strstr("aaaab", "aaab"), "aaab") == 0);
  CHECK(strstr("", "a") == NULL);
  CHECK(strstr("", "") != NULL);

  CHECK(strspn(text, "leh") == 4);
  CHECK(strspn(text, "") == 0);
  CHECK(strspn(text, "abcdefghijklmnopqrstuvwxyz, ") == 12);
  CHECK(strcspn(text, ",") == 5);
  CHECK(strcspn(text, "") == 12);
  CHECK(strcspn(text, "xyzw") == 7);

  CHECK(strpbrk(text, ", ") == text + 5);
  CHECK(strpbrk(text, "dw") == text + 7);
  CHECK(strpbrk(text, "xyz") == NULL);
  CHECK(strpbrk(text, "") == NULL);
}

static void token_functions(void) {
  char buffer[32];
  char *state;
  char *token;

  // Leading and repeated delimiters are skipped.
  strcpy(buffer, ",,a,bc;;d,");
  token = strtok_r(buffer, ",;", &state);
  CHECK(token == buffer + 2 && strcmp(token, "a") == 0);
  token = strtok_r(NULL, ",;", &state);
  CHECK(token == buffer + 4 && strcmp(token, "bc") == 0);
  token = strtok_r(NULL, ",;", &state);
  CHECK(token == buffer + 8 && strcmp(token, "d") == 0);
  CHECK(strtok_r(NULL, ",;", &state) == NULL);
  CHECK(strtok_r(NULL, ",;", &state) == NULL);

  // A string of delimiters has no token; the delimiter set may change.
  strcpy(buffer, ";;;");
  CHECK(strtok_r(buffer, ";", &state) == NULL);
  strcpy(buffer, "a b,c");
  token = strtok_r(buffer, " ", &state);
  CHECK(token != NULL && strcmp(token, "a") == 0);
  token = strtok_r(NULL, ",", &state);
  CHECK(token != NULL && strcmp(token, "b") == 0);
  token = strtok_r(NULL, ",", &state);
  CHECK(token != NULL && strcmp(token, "c") == 0);
  CHECK(strtok_r(NULL, ",", &state) == NULL);
}

int udonlibc_string_tests(udonlibc_test_failure *failure) {
  report = failure;
  failures = 0;
  memory_functions();
  copy_functions();
  length_and_comparison_functions();
  search_functions();
  token_functions();
  return failures;
}
