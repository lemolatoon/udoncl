/*
 * The link-time I/O hooks of the UdonLibC <stdio.h>.
 *
 * Every stdio function reads and writes through udonlibc_write and
 * udonlibc_read, and fflush calls udonlibc_flush.
 * Exactly one provider defines them: a bundled backend that the Host links
 * (UdonLibC::stdio_buffer or UdonLibC::stdio_debuglog) or the Host's own
 * definitions. A Host that calls a stdio function without a provider fails
 * to compile ("Unity library helper requires a definition:
 * udonlibc_write"). A Host that defines them and also links a backend,
 * whose definitions are Host sources, or that links both backends, has two
 * definitions and fails to link.
 *
 * fd is 0 (stdin), 1 (stdout) or 2 (stderr).
 *
 * udonlibc_write writes up to n bytes and returns how many it wrote, or -1
 * on an error. stdio calls it again for the rest of a partial write; a
 * return of 0 or -1 ends the write and sets the error indicator of the
 * stream.
 *
 * udonlibc_read reads up to n bytes into buf and returns how many it read,
 * 0 when no input is available (the end of the file), or -1 on an error.
 *
 * udonlibc_flush(fd) writes out what a backend buffers for stdout (1) or
 * stderr (2) and returns 0, or -1 on an error, which fflush reports as EOF
 * with the error indicator of the stream set; fflush(NULL) flushes both.
 * It is optional: the link library defines a weak udonlibc_flush that
 * returns 0, and a backend or Host definition replaces it.
 */
#ifndef _UDONLIBC_STDIO_HOOKS_H_
#define _UDONLIBC_STDIO_HOOKS_H_

#include <sys/cdefs.h>

#define __need_size_t
#include <stddef.h>

_BEGIN_STD_C

int udonlibc_write(int fd, const void *buf, size_t n);
int udonlibc_read(int fd, void *buf, size_t n);
int udonlibc_flush(int fd);

_END_STD_C

#endif /* _UDONLIBC_STDIO_HOOKS_H_ */
