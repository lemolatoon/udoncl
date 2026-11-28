// The user streams that fdevopen allocates, and fclose. As in Picolibc's
// fdevopen.c, a stream is open for writing when it has a put function and
// for reading when it has a get function; calloc leaves the UdonLibC fields
// zero, which makes it a user stream (UDONLIBC_SINK_FUNCTIONS). fdevopen
// links calloc, so a Host that calls it needs UdonLibC::heap or its own
// sbrk ("requires a definition: sbrk" otherwise), like malloc.
#include <stdlib.h>

#include "stdio_private.h"

FILE *fdevopen(int (*put)(char, FILE *), int (*get)(FILE *),
               int (*flush)(FILE *)) {
  if (!put && !get)
    return NULL;
  FILE *stream = calloc(1, sizeof *stream);
  if (!stream)
    return NULL;
  stream->flags = UDONLIBC_FILE_ALLOCATED;
  if (get) {
    stream->get = get;
    stream->flags |= UDONLIBC_FILE_READ;
  }
  if (put) {
    stream->put = put;
    stream->flags |= UDONLIBC_FILE_WRITE;
  }
  stream->flush = flush;
  return stream;
}

// Picolibc's fclose closes only the FILEs of fdevopen (which flush and free
// them); this one flushes every FILE, as C requires, and frees those of
// fdevopen.
int fclose(FILE *stream) {
  int status = fflush(stream);
  if (stream->flags & UDONLIBC_FILE_ALLOCATED)
    free(stream);
  return status;
}
