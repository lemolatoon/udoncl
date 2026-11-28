// The output primitives of print.h over one sink, included once by print.c
// (a FILE) and once by print_string.c (a string). The conversions follow
// Picolibc's vfprintf (third_party/picolibc/libc/stdio/vfprintf.c and
// vfprintf_{int,str,char}.c) step by step, so they produce its bytes; only
// the grouping of the bytes into writes differs. The including source
// defines:
//
// - PRINT_FUNCTION(name): the name of a primitive, from its suffix;
// - PRINT_SINK: the parameters of the sink, and PRINT_FAILED(count), true
//   when an earlier primitive of the call failed;
// - PRINT_WRITE(bytes, length) and PRINT_FILL(c, length): output `length`
//   bytes at the running `count`, or that many copies of `c`; each is true
//   when the sink took them all, and is not evaluated for a length of 0;
// - PRINT_FAIL(): the result of a failed output.
//
// No include guard: this file is a template.

// Outputs `length` bytes, or ends the primitive with PRINT_FAIL().
#define PRINT_EMIT(bytes, length)                                              \
  do {                                                                         \
    size_t emit_length = (length);                                             \
    if (emit_length) {                                                         \
      if (!PRINT_WRITE((bytes), emit_length))                                  \
        return PRINT_FAIL();                                                   \
      count += (int)emit_length;                                               \
    }                                                                          \
  } while (0)

#define PRINT_PAD(c, length)                                                   \
  do {                                                                         \
    size_t pad_length = (length);                                              \
    if (pad_length) {                                                          \
      if (!PRINT_FILL((c), pad_length))                                        \
        return PRINT_FAIL();                                                   \
      count += (int)pad_length;                                                \
    }                                                                          \
  } while (0)

int PRINT_FUNCTION(text)(PRINT_SINK, int count, const char *text, int length) {
  if (PRINT_FAILED(count))
    return count;
  PRINT_EMIT(text, (size_t)length);
  return count;
}

// The `size` bytes at `bytes` padded to `width` with spaces: the str_lpad
// tail of vfprintf that %c and %s share, and its trailing width.
static int PRINT_FUNCTION(padded)(PRINT_SINK, int count, const char *bytes,
                                  size_t size, int width, int flags) {
  if (width < 0) {
    width = -width;
    flags |= UDONLIBC_PRINT_LEFT;
  }
  if (!(flags & UDONLIBC_PRINT_LEFT) && (size_t)width > size) {
    PRINT_PAD(' ', (size_t)width - size);
    width = (int)size;
  }
  width -= (int)size;
  PRINT_EMIT(bytes, size);
  if (width > 0)
    PRINT_PAD(' ', (size_t)width);
  return count;
}

int PRINT_FUNCTION(char)(PRINT_SINK, int count, int c, int width, int flags) {
  if (PRINT_FAILED(count))
    return count;
  char byte = (char)c;
  return PRINT_FUNCTION(padded)(PRINT_SINK_ARGUMENTS, count, &byte, 1, width,
                                flags);
}

int PRINT_FUNCTION(string)(PRINT_SINK, int count, const char *value, int width,
                           int precision, int flags) {
  if (PRINT_FAILED(count))
    return count;
  if (!value)
    value = "(null)";
  // strnlen(value, precision), or strlen without a precision.
  size_t limit = precision < 0 ? SIZE_MAX : (size_t)precision;
  size_t size = 0;
  while (size < limit && value[size])
    ++size;
  return PRINT_FUNCTION(padded)(PRINT_SINK_ARGUMENTS, count, value, size, width,
                                flags);
}

// The rest of an integer conversion once its digits are known: the `length`
// digits at `digits`, most significant first, of the magnitude of a value
// that is `negative` or not, in `base`.
static int PRINT_FUNCTION(number)(PRINT_SINK, int count, const char *digits,
                                  int length, int negative, int width,
                                  int precision, int flags) {
  int base = flags >> UDONLIBC_PRINT_BASE_SHIFT;
  if (width < 0) {
    width = -width;
    flags |= UDONLIBC_PRINT_LEFT;
  }
  int prec = precision < 0 ? 0 : precision;
  int len = length;
  if (precision >= 0) {
    // The 0 flag is ignored with a precision.
    flags &= ~UDONLIBC_PRINT_ZERO;
    if (len < prec) {
      len = prec;
      // No leading 0 of the alternate octal form when zeros pad already.
      if (base == 8)
        flags &= ~UDONLIBC_PRINT_ALT;
    }
  }
  char prefix[2];
  size_t prefix_length = 0;
  if (flags & UDONLIBC_PRINT_ALT) {
    prefix[prefix_length++] = '0';
    if (base == 16)
      prefix[prefix_length++] = flags & UDONLIBC_PRINT_UPPER ? 'X' : 'x';
  } else if (negative ||
             (flags & (UDONLIBC_PRINT_PLUS | UDONLIBC_PRINT_SPACE))) {
    prefix[prefix_length++] = negative                      ? '-'
                              : flags & UDONLIBC_PRINT_PLUS ? '+'
                                                            : ' ';
  }
  len += (int)prefix_length;
  if (!(flags & UDONLIBC_PRINT_LEFT)) {
    // Zeros pad with the loop of the precision.
    if (flags & UDONLIBC_PRINT_ZERO) {
      prec = length;
      if (len < width) {
        prec += width - len;
        len = width;
      }
    }
    if (len < width) {
      PRINT_PAD(' ', (size_t)(width - len));
      len = width;
    }
  }
  width -= len;
  PRINT_EMIT(prefix, prefix_length);
  if (prec > length)
    PRINT_PAD('0', (size_t)(prec - length));
  PRINT_EMIT(digits, (size_t)length);
  if (width > 0)
    PRINT_PAD(' ', (size_t)width);
  return count;
}

// The digit of `value` (0 to 15) in the case of `flags`.
#define PRINT_DIGIT(value, flags)                                              \
  ((char)((value) < 10                                                         \
              ? '0' + (value)                                                  \
              : ((flags) & UDONLIBC_PRINT_UPPER ? 'A' : 'a') + (value) - 10))

// The flags that Picolibc drops for the conversion of a value that is zero
// or not.
static int PRINT_FUNCTION(integer_flags)(int flags, int zero) {
  if (flags & UDONLIBC_PRINT_SIGNED)
    return flags & ~UDONLIBC_PRINT_ALT;
  flags &= ~(UDONLIBC_PRINT_PLUS | UDONLIBC_PRINT_SPACE);
  // %u has no alternate form, and a zero gets none.
  if ((flags >> UDONLIBC_PRINT_BASE_SHIFT) == 10 || zero)
    flags &= ~UDONLIBC_PRINT_ALT;
  return flags;
}

int PRINT_FUNCTION(int32)(PRINT_SINK, int count, uint32_t value, int width,
                          int precision, int flags) {
  if (PRINT_FAILED(count))
    return count;
  int negative = (flags & UDONLIBC_PRINT_SIGNED) && (int32_t)value < 0;
  if (negative)
    value = -value;
  flags = PRINT_FUNCTION(integer_flags)(flags, value == 0);
  uint32_t base = (uint32_t)(flags >> UDONLIBC_PRINT_BASE_SHIFT);
  // 11 octal digits of the largest value.
  char digits[11];
  char *end = digits + sizeof digits;
  char *first = end;
  // A zero with a precision of 0 has no digits.
  if (value != 0 || precision != 0) {
    do {
      uint32_t digit = value % base;
      *--first = PRINT_DIGIT(digit, flags);
      value /= base;
    } while (value);
  }
  return PRINT_FUNCTION(number)(PRINT_SINK_ARGUMENTS, count, first,
                                (int)(end - first), negative, width, precision,
                                flags);
}

int PRINT_FUNCTION(int64)(PRINT_SINK, int count, uint64_t value, int width,
                          int precision, int flags) {
  if (PRINT_FAILED(count))
    return count;
  int negative = (flags & UDONLIBC_PRINT_SIGNED) && (int64_t)value < 0;
  if (negative)
    value = -value;
  flags = PRINT_FUNCTION(integer_flags)(flags, value == 0);
  uint64_t base = (uint64_t)(flags >> UDONLIBC_PRINT_BASE_SHIFT);
  // 22 octal digits of the largest value.
  char digits[22];
  char *end = digits + sizeof digits;
  char *first = end;
  if (value != 0 || precision != 0) {
    do {
      uint64_t digit = value % base;
      *--first = PRINT_DIGIT(digit, flags);
      value /= base;
    } while (value);
  }
  return PRINT_FUNCTION(number)(PRINT_SINK_ARGUMENTS, count, first,
                                (int)(end - first), negative, width, precision,
                                flags);
}

#undef PRINT_EMIT
#undef PRINT_PAD
#undef PRINT_DIGIT
