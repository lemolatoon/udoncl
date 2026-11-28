/*
 * <stdio.h> of UdonLibC, stage 1: unbuffered byte I/O on stdin, stdout and
 * stderr.
 *
 * Picolibc's tinystdio is not used yet. Its FILE carries put, get and flush
 * function pointers, and the Host lowers no indirect call; its printf and
 * scanf families need varargs. Stage 3 replaces this header with tinystdio
 * once indirect calls are lowered (docs/architecture/host-libc.md).
 *
 * FILE is layout-compatible with Picolibc's struct __file (the unget
 * buffer, the flags byte and the put, get and flush function pointers),
 * followed by UdonLibC's own fields: a sink, which is a stream, a string
 * buffer or the functions of the FILE. The three
 * streams are FILEs of the library, returned by __udonlibc_stream(fd) for
 * the file descriptors 0 (stdin), 1 (stdout) and 2 (stderr), with null
 * function pointers.
 *
 * The streams read and write through the link-time hooks
 * udonlibc_write and udonlibc_read (<udonlibc/stdio_hooks.h>), which exactly
 * one provider defines: a bundled backend such as UdonLibC::stdio_buffer, or
 * the Host itself. UdonLibC buffers no output: fflush calls the optional
 * hook udonlibc_flush, which a backend that buffers lines defines.
 * The end-of-file indicator is sticky: after fgetc returns EOF, new input
 * is read only after clearerr.
 *
 * A user stream is a FILE of the Host whose put, get and flush functions
 * do its I/O, as in Picolibc: FDEV_SETUP_STREAM(put, get, flush, flags)
 * initializes one, and fdevopen(put, get, flush) allocates one with calloc
 * (which needs UdonLibC::heap or a Host sbrk, like malloc) and fclose frees
 * it. Every function of this header calls put once per byte it writes and
 * get once per byte it reads, and fflush calls flush; the hooks are not
 * used. A put returns the byte, or a negative value on an error; a get
 * returns the byte as an unsigned char, _FDEV_EOF at the end of the input
 * or _FDEV_ERR on an error. A put or get that fails, or is null, sets the
 * error indicator (_FDEV_EOF sets the end-of-file indicator); a flush that
 * returns a negative value makes fflush return EOF with the error
 * indicator set, and a null flush succeeds. A stream not open for writing
 * writes nothing, and one not open for reading reads nothing and sets the
 * error indicator. fflush(NULL) flushes only stdout and stderr. The Host
 * has no recursion, and udonclc cannot tell which FILE a call reaches: a
 * put that writes, a get that reads or a flush that flushes through these
 * functions, on any FILE, makes the program recursive, which udonclc
 * rejects. They may call the hooks and snprintf, and a get may flush.
 *
 * Only the functions UdonLibC provides are declared, so a call of scanf
 * fails in Clang instead of at link time.
 */
#ifndef _UDONLIBC_STDIO_H_
#define _UDONLIBC_STDIO_H_

#include <sys/cdefs.h>

#define __need_size_t
#define __need_NULL
#include <stddef.h>
/* __gnuc_va_list, without the va_list of <stdarg.h>. */
#define __need___va_list
#include <stdarg.h>

_BEGIN_STD_C

/* Spelled as in Picolibc's <wchar.h>, which declares FILE too. */
#ifndef ___FILE_DECLARED
typedef struct __file __FILE;
#define ___FILE_DECLARED
#endif
#ifndef _FILE_DECLARED
typedef __FILE FILE;
#define _FILE_DECLARED
#endif

struct __file {
  /* Picolibc's struct __file. UdonLibC has no ungetc. */
  unsigned short unget;
  unsigned char flags; /* _FDEV_SETUP_READ, _FDEV_SETUP_WRITE, indicators */
  int (*put)(char, struct __file *);
  int (*get)(struct __file *);
  int (*flush)(struct __file *);
  /* UdonLibC's own fields: zero in a user stream. */
  int __sink;
  int __fd;
  char *__pos;
  size_t __space;
};

#define EOF (-1)

/* The flags of a user stream: open for reading, writing or both. */
#define _FDEV_SETUP_READ 0x01
#define _FDEV_SETUP_WRITE 0x02
#define _FDEV_SETUP_RW (_FDEV_SETUP_READ | _FDEV_SETUP_WRITE)
/* What the get function of a user stream returns on an error and at the
 * end of the input. */
#define _FDEV_ERR (-1)
#define _FDEV_EOF (-2)

/* The initializer of a user stream with the functions `put`, `get` and
 * `flush` (each may be null) and the _FDEV_SETUP_* `flags`. */
#define FDEV_SETUP_STREAM(__put, __get, __flush, __flags)                      \
  {                                                                            \
      .flags = (__flags),                                                      \
      .put = (__put),                                                          \
      .get = (__get),                                                          \
      .flush = (__flush),                                                      \
  }

/* A user stream allocated with calloc, open for writing when `put` is not
 * null and for reading when `get` is not null; NULL when both are null or
 * the allocation fails. */
FILE *fdevopen(int (*__put)(char, FILE *), int (*__get)(FILE *),
               int (*__flush)(FILE *));
/* Flushes the stream and frees it if fdevopen allocated it. Returns 0, or
 * EOF when the flush fails. */
int fclose(FILE *__stream);
#define fdev_close(f) (fflush(f))

FILE *__udonlibc_stream(int __fd) __attribute__((__const__));
#define stdin (__udonlibc_stream(0))
#define stdout (__udonlibc_stream(1))
#define stderr (__udonlibc_stream(2))

int fputc(int __c, FILE *__stream);
int putc(int __c, FILE *__stream);
int putchar(int __c);
int fputs(const char *__restrict __s, FILE *__restrict __stream);
int puts(const char *__s);
size_t fwrite(const void *__restrict __ptr, size_t __size, size_t __nmemb,
              FILE *__restrict __stream);
int fflush(FILE *__stream);

int fgetc(FILE *__stream);
int getc(FILE *__stream);
int getchar(void);
char *fgets(char *__restrict __s, int __n, FILE *__restrict __stream);
size_t fread(void *__restrict __ptr, size_t __size, size_t __nmemb,
             FILE *__restrict __stream);

/*
 * The printf family: Picolibc's vfprintf with every conversion except %n
 * and wide characters, positional arguments included. %e %f %g %a format
 * the double a float argument is promoted to. printf, fprintf, vprintf and
 * vfprintf write each byte through udonlibc_write and return the bytes
 * written, or a negative value with the error indicator set when a write
 * fails; stdin is not open for writing (EOF).
 *
 * UDONLIBC_PRINTF_INT (UdonLibC::printf_int) selects Picolibc's integer
 * variant instead: each function is named __i_<name> (the assembler label
 * of its declaration), which the link library defines over __i_vfprintf.
 * It has no float engine (%e %f %g %a consume their argument and print
 * "*float*") and no positional arguments.
 */
#ifdef UDONLIBC_PRINTF_INT
#define __UDONLIBC_PRINTF_NAME(name) __asm__("__i_" #name)
#else
#define __UDONLIBC_PRINTF_NAME(name)
#endif
int printf(const char *__restrict __format, ...) __UDONLIBC_PRINTF_NAME(printf)
    __attribute__((__format__(__printf__, 1, 2)));
int fprintf(FILE *__restrict __stream, const char *__restrict __format, ...)
    __UDONLIBC_PRINTF_NAME(fprintf)
        __attribute__((__format__(__printf__, 2, 3)));
int vprintf(const char *__restrict __format, __gnuc_va_list __ap)
    __UDONLIBC_PRINTF_NAME(vprintf)
        __attribute__((__format__(__printf__, 1, 0)));
int vfprintf(FILE *__restrict __stream, const char *__restrict __format,
             __gnuc_va_list __ap) __UDONLIBC_PRINTF_NAME(vfprintf)
    __attribute__((__format__(__printf__, 2, 0)));
int sprintf(char *__restrict __s, const char *__restrict __format, ...)
    __UDONLIBC_PRINTF_NAME(sprintf)
        __attribute__((__format__(__printf__, 2, 3)));
int snprintf(char *__restrict __s, size_t __n, const char *__restrict __format,
             ...) __UDONLIBC_PRINTF_NAME(snprintf)
    __attribute__((__format__(__printf__, 3, 4)));
int vsprintf(char *__restrict __s, const char *__restrict __format,
             __gnuc_va_list __ap) __UDONLIBC_PRINTF_NAME(vsprintf)
    __attribute__((__format__(__printf__, 2, 0)));
int vsnprintf(char *__restrict __s, size_t __n, const char *__restrict __format,
              __gnuc_va_list __ap) __UDONLIBC_PRINTF_NAME(vsnprintf)
    __attribute__((__format__(__printf__, 3, 0)));

int feof(FILE *__stream);
int ferror(FILE *__stream);
void clearerr(FILE *__stream);

_END_STD_C

#endif /* _UDONLIBC_STDIO_H_ */
