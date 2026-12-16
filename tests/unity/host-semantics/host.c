#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <udoncl/export.h>
#include <udonlibc/stdio_hooks.h>

UDONCL_PROGRAM("host_semantics");

static unsigned char bytes[] = {10, 20, 30, 40, 50, 60};
static const char original[] = "abcd";
static const char other[] = "wxyz";
static char first[5], second[5];
static char formatted[16];

struct Row {
  int value;
  float scale;
  unsigned short level;
  unsigned char tag;
};

static struct Row rows[] = {{-20, 2.5f, 257, 9}, {3, -1.25f, 511, 4}};
static struct Row *cells;

UDONCL_EXPORT int narrow_signed(int value) { return (int8_t)value; }

UDONCL_EXPORT int narrow_unsigned(int value) { return (uint16_t)value; }

UDONCL_EXPORT int move_overlapping(int count) {
  memmove(bytes + 1, bytes, (unsigned)count & 3);
  return bytes[3];
}

UDONCL_EXPORT int byte_at(int index) { return bytes[index & 3]; }

UDONCL_EXPORT float row_scale(int index) { return rows[index & 1].scale; }

UDONCL_EXPORT int copy_row(int index) {
  rows[1] = rows[index & 1];
  return rows[1].value + rows[1].level + rows[1].tag;
}

static int inc(int value) { return value + 1; }
static int twice(int value) { return value * 2; }
static int (*const operations[])(int) = {inc, twice};

UDONCL_EXPORT int apply_operation(int index, int value) {
  return operations[index & 1](value);
}

UDONCL_NOINLINE static int mix(int left, int right) { return left * 3 - right; }

UDONCL_EXPORT int call_noinline(int value, int other_value) {
  return mix(value, other_value) + mix(other_value, value + 1);
}

static int read_arguments(int count, ...) {
  va_list values;
  va_start(values, count);
  int result = 0;
  for (int index = 0; index < count; ++index)
    result = result * 3 + va_arg(values, int);
  va_end(values);
  return result;
}

UDONCL_EXPORT int variadic_arguments(int first_value, int second_value) {
  return read_arguments(3, first_value, second_value, -4);
}

UDONCL_NOINLINE static int copy_read(char *out, const char *src, int index) {
  memcpy(out, src, 5);
  return out[index & 3];
}

UDONCL_EXPORT int clone_string_copies(int index) {
  return copy_read(first, original, index) + copy_read(second, other, index);
}

UDONCL_EXPORT int add_to_cell(int index, int delta) {
  if (!cells)
    cells = calloc(4, sizeof(*cells));
  if (!cells)
    return -1;
  struct Row *cell = &cells[index & 3];
  cell->value += delta;
  return cell->value;
}

UDONCL_EXPORT int format_integer(int value) {
  return snprintf(formatted, sizeof(formatted), "x=%04d", value);
}

UDONCL_EXPORT int formatted_byte(int index) { return formatted[index & 15]; }

static int compare_ascending(const void *left, const void *right) {
  int first_value = *(const int *)left, second_value = *(const int *)right;
  return (first_value > second_value) - (first_value < second_value);
}

UDONCL_EXPORT int sort_and_search(int key) {
  int data[] = {7, -4, key, 0};
  qsort(data, 4, sizeof(*data), compare_ascending);
  const int *found = bsearch(&key, data, 4, sizeof(*data), compare_ascending);
  return found ? (int)(found - data) : -1;
}

static char stream_bytes[16];
static int stream_size;
static char stdout_bytes[16];
static int stdout_size;

int udonlibc_write(int fd, const void *data, size_t size) {
  if (fd != 1 || size > sizeof(stdout_bytes) - (unsigned)stdout_size)
    return -1;
  const char *bytes = data;
  for (size_t index = 0; index < size; ++index)
    stdout_bytes[stdout_size++ & 15] = bytes[index];
  return (int)size;
}

int udonlibc_read(int fd, void *data, size_t size) {
  (void)fd;
  (void)data;
  (void)size;
  return 0;
}

static int put_stream(char value, FILE *stream) {
  (void)stream;
  if (stream_size == (int)sizeof(stream_bytes))
    return _FDEV_ERR;
  stream_bytes[stream_size++ & 15] = value;
  return (unsigned char)value;
}

static FILE stream =
    FDEV_SETUP_STREAM(put_stream, NULL, NULL, _FDEV_SETUP_WRITE);

UDONCL_EXPORT int write_stream(int value) {
  return fprintf(&stream, "%d!", value);
}

UDONCL_EXPORT int stream_byte(int index) { return stream_bytes[index & 15]; }

UDONCL_EXPORT int write_stdout(int value) {
  int count = printf("%d!", value);
  return fflush(stdout) == 0 ? count : -1;
}

UDONCL_EXPORT int stdout_byte(int index) { return stdout_bytes[index & 15]; }
