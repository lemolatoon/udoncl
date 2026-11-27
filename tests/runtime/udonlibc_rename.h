// Gives every UdonLibC symbol the name udonlibc_<name> in the native UdonLibC
// tests (tests/build/udonlibc_native.py), which include this header first in
// the library sources and in the tests. The assembler names of these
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
