// Gives every UdonLibC symbol the name udonlibc_<name> in the native UdonLibC
// tests (tests/infrastructure/udonlibc_native.py), which include this header
// first in the library sources and in the tests. The assembler names of these
// declarations carry over to the later declarations and definitions, also
// where Picolibc #undefs a name, so the native C library the test driver uses
// is never replaced.
#ifndef UDONLIBC_RENAME_H
#define UDONLIBC_RENAME_H

#include <stddef.h>

#define UDONLIBC_RENAME(name) __asm__("udonlibc_" #name)

// <ctype.h>
int isalnum(int) UDONLIBC_RENAME(isalnum);
int isalpha(int) UDONLIBC_RENAME(isalpha);
int isblank(int) UDONLIBC_RENAME(isblank);
int iscntrl(int) UDONLIBC_RENAME(iscntrl);
int isdigit(int) UDONLIBC_RENAME(isdigit);
int isgraph(int) UDONLIBC_RENAME(isgraph);
int islower(int) UDONLIBC_RENAME(islower);
int isprint(int) UDONLIBC_RENAME(isprint);
int ispunct(int) UDONLIBC_RENAME(ispunct);
int isspace(int) UDONLIBC_RENAME(isspace);
int isupper(int) UDONLIBC_RENAME(isupper);
int isxdigit(int) UDONLIBC_RENAME(isxdigit);
int tolower(int) UDONLIBC_RENAME(tolower);
int toupper(int) UDONLIBC_RENAME(toupper);

// <errno.h>
extern int errno UDONLIBC_RENAME(errno);

// <math.h>: the functions implemented in C.
float truncf(float) UDONLIBC_RENAME(truncf);
float roundf(float) UDONLIBC_RENAME(roundf);
float modff(float, float *) UDONLIBC_RENAME(modff);
float copysignf(float, float) UDONLIBC_RENAME(copysignf);
float fmaf(float, float, float) UDONLIBC_RENAME(fmaf);
float fmodf(float, float) UDONLIBC_RENAME(fmodf);
float fmaxf(float, float) UDONLIBC_RENAME(fmaxf);
float fminf(float, float) UDONLIBC_RENAME(fminf);
float ldexpf(float, int) UDONLIBC_RENAME(ldexpf);
float frexpf(float, int *) UDONLIBC_RENAME(frexpf);
int __fpclassifyf(float) UDONLIBC_RENAME(__fpclassifyf);

// <stdlib.h>
int abs(int) UDONLIBC_RENAME(abs);
long labs(long) UDONLIBC_RENAME(labs);
long long llabs(long long) UDONLIBC_RENAME(llabs);
int atoi(const char *) UDONLIBC_RENAME(atoi);
long atol(const char *) UDONLIBC_RENAME(atol);
long long atoll(const char *) UDONLIBC_RENAME(atoll);
long strtol(const char *__restrict, char **__restrict, int)
    UDONLIBC_RENAME(strtol);
unsigned long strtoul(const char *__restrict, char **__restrict, int)
    UDONLIBC_RENAME(strtoul);
long long strtoll(const char *__restrict, char **__restrict, int)
    UDONLIBC_RENAME(strtoll);
unsigned long long strtoull(const char *__restrict, char **__restrict, int)
    UDONLIBC_RENAME(strtoull);
void *malloc(size_t) UDONLIBC_RENAME(malloc);
void free(void *) UDONLIBC_RENAME(free);
void cfree(void *) UDONLIBC_RENAME(cfree);
void *calloc(size_t, size_t) UDONLIBC_RENAME(calloc);
void *realloc(void *, size_t) UDONLIBC_RENAME(realloc);
int rand(void) UDONLIBC_RENAME(rand);
void srand(unsigned) UDONLIBC_RENAME(srand);
int rand_r(unsigned *) UDONLIBC_RENAME(rand_r);
long random(void) UDONLIBC_RENAME(random);
void srandom(unsigned) UDONLIBC_RENAME(srandom);
void qsort(void *, size_t, size_t, int (*)(const void *, const void *))
    UDONLIBC_RENAME(qsort);
void *bsearch(const void *, const void *, size_t, size_t,
              int (*)(const void *, const void *)) UDONLIBC_RENAME(bsearch);
// <stdlib.h> declares the GNU qsort_r with _GNU_SOURCE and otherwise a BSD
// qsort_r whose assembler name is __bsd_qsort_r, so both are renamed without
// declaring their types.
#pragma redefine_extname qsort_r udonlibc_qsort_r
#pragma redefine_extname __bsd_qsort_r udonlibc___bsd_qsort_r
// div_t, ldiv_t and lldiv_t are defined only by <stdlib.h>, which must not be
// included before the feature test macros of the sources.
#pragma redefine_extname div udonlibc_div
#pragma redefine_extname ldiv udonlibc_ldiv
#pragma redefine_extname lldiv udonlibc_lldiv

// <stdio.h>: the Picolibc sources include Picolibc's own <stdio.h>
// (tinystdio, through local-stdio.h), whose FILE differs from the UdonLibC
// FILE, so these functions are renamed without declaring their types.
#pragma redefine_extname fputc udonlibc_fputc
#pragma redefine_extname putc udonlibc_putc
#pragma redefine_extname putchar udonlibc_putchar
#pragma redefine_extname fputs udonlibc_fputs
#pragma redefine_extname puts udonlibc_puts
#pragma redefine_extname fwrite udonlibc_fwrite
#pragma redefine_extname fflush udonlibc_fflush
#pragma redefine_extname fgetc udonlibc_fgetc
#pragma redefine_extname getc udonlibc_getc
#pragma redefine_extname getchar udonlibc_getchar
#pragma redefine_extname fgets udonlibc_fgets
#pragma redefine_extname fread udonlibc_fread
#pragma redefine_extname feof udonlibc_feof
#pragma redefine_extname ferror udonlibc_ferror
#pragma redefine_extname clearerr udonlibc_clearerr
#pragma redefine_extname fdevopen udonlibc_fdevopen
#pragma redefine_extname fclose udonlibc_fclose
#pragma redefine_extname printf udonlibc_printf
#pragma redefine_extname fprintf udonlibc_fprintf
#pragma redefine_extname sprintf udonlibc_sprintf
#pragma redefine_extname snprintf udonlibc_snprintf
#pragma redefine_extname vprintf udonlibc_vprintf
#pragma redefine_extname vfprintf udonlibc_vfprintf
#pragma redefine_extname vsprintf udonlibc_vsprintf
#pragma redefine_extname vsnprintf udonlibc_vsnprintf

// <unistd.h>: the arena of malloc (heap.c).
void *sbrk(ptrdiff_t) UDONLIBC_RENAME(sbrk);

// <string.h>
void *memchr(const void *, int, size_t) UDONLIBC_RENAME(memchr);
int memcmp(const void *, const void *, size_t) UDONLIBC_RENAME(memcmp);
void *memcpy(void *__restrict, const void *__restrict, size_t)
    UDONLIBC_RENAME(memcpy);
void *memmove(void *, const void *, size_t) UDONLIBC_RENAME(memmove);
void *memset(void *, int, size_t) UDONLIBC_RENAME(memset);
char *strcat(char *__restrict, const char *__restrict) UDONLIBC_RENAME(strcat);
char *strchr(const char *, int) UDONLIBC_RENAME(strchr);
int strcmp(const char *, const char *) UDONLIBC_RENAME(strcmp);
char *strcpy(char *__restrict, const char *__restrict) UDONLIBC_RENAME(strcpy);
size_t strcspn(const char *, const char *) UDONLIBC_RENAME(strcspn);
size_t strlen(const char *) UDONLIBC_RENAME(strlen);
char *strncat(char *__restrict, const char *__restrict, size_t)
    UDONLIBC_RENAME(strncat);
int strncmp(const char *, const char *, size_t) UDONLIBC_RENAME(strncmp);
char *strncpy(char *__restrict, const char *__restrict, size_t)
    UDONLIBC_RENAME(strncpy);
size_t strnlen(const char *, size_t) UDONLIBC_RENAME(strnlen);
char *strpbrk(const char *, const char *) UDONLIBC_RENAME(strpbrk);
char *strrchr(const char *, int) UDONLIBC_RENAME(strrchr);
size_t strspn(const char *, const char *) UDONLIBC_RENAME(strspn);
char *strstr(const char *, const char *) UDONLIBC_RENAME(strstr);
char *strtok_r(char *__restrict, const char *__restrict, char **__restrict)
    UDONLIBC_RENAME(strtok_r);
char *__strtok_r(char *, const char *, char **, int)
    UDONLIBC_RENAME(__strtok_r);

#endif
