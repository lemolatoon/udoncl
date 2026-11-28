/*
 * <stdio.h> of UdonLibC, stage 1: unbuffered byte I/O on stdin, stdout and
 * stderr.
 *
 * Picolibc's tinystdio is not used yet. Its FILE carries put, get and flush
 * function pointers, and the Host lowers no indirect call; its printf and
 * scanf families need varargs. Stage 3 replaces this header with tinystdio
 * once indirect calls are lowered (docs/architecture/host-libc.md).
 *
 * FILE is opaque. The library's FILE is layout-compatible with Picolibc's
 * struct __file (its flags byte, with null put, get and flush pointers),
 * followed by a sink: a stream or a string buffer. The three
 * streams are FILEs of the library, returned by __udonlibc_stream(fd) for
 * the file descriptors 0 (stdin), 1 (stdout) and 2 (stderr): udonclc links
 * a Host declaration of a library global only if both have the same type,
 * and the Host's FILE is incomplete.
 *
 * Every function reads and writes through the link-time hooks
 * udonlibc_write and udonlibc_read (<udonlibc/stdio_hooks.h>), which exactly
 * one provider defines: a bundled backend such as UdonLibC::stdio_buffer, or
 * the Host itself. UdonLibC buffers no output: fflush calls the optional
 * hook udonlibc_flush, which a backend that buffers lines defines.
 * The end-of-file indicator is sticky: after fgetc returns EOF, new input
 * is read only after clearerr.
 *
 * Only the functions UdonLibC provides are declared, so a call of printf
 * fails in Clang instead of at link time.
 */
#ifndef _UDONLIBC_STDIO_H_
#define _UDONLIBC_STDIO_H_

#include <sys/cdefs.h>

#define __need_size_t
#define __need_NULL
#include <stddef.h>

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

#define EOF (-1)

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

int feof(FILE *__stream);
int ferror(FILE *__stream);
void clearerr(FILE *__stream);

_END_STD_C

#endif /* _UDONLIBC_STDIO_H_ */
