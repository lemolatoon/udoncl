/*
 * <stdio.h> of UdonLibC, stage 1: unbuffered byte I/O on stdin, stdout and
 * stderr.
 *
 * Picolibc's tinystdio is not used yet. Its FILE carries put, get and flush
 * function pointers, and the Host lowers no indirect call; its printf and
 * scanf families need varargs. Stage 3 replaces this header with tinystdio
 * once indirect calls are lowered (docs/architecture/host-libc.md).
 *
 * FILE is opaque: the three streams are its only objects. A stream is one
 * byte of __udonlibc_streams, which holds its end-of-file and error
 * indicators, and its index is the stream's file descriptor (0 stdin,
 * 1 stdout, 2 stderr). The streams are not FILE structures because udonclc
 * links a Host declaration of a library global only if both have the same
 * type, and the Host's incomplete FILE is not the library's FILE.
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

extern unsigned char __udonlibc_streams[3];
#define stdin ((FILE *)&__udonlibc_streams[0])
#define stdout ((FILE *)&__udonlibc_streams[1])
#define stderr ((FILE *)&__udonlibc_streams[2])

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
