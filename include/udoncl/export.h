#ifndef UDONCL_EXPORT_H
#define UDONCL_EXPORT_H

/*
 * UdonCL Host source annotations.  Clang serializes them into
 * llvm.global.annotations, which udonclc consumes after all Host translation
 * units have been linked.
 *
 * UDONCL_EXPORT marks a Host C function as a public UdonCL export.
 * Suspension is inferred from the call graph; it is deliberately not part of
 * the source annotation.
 *
 * UDONCL_EXPORT_WHILE_BUSY marks an export that the generated U# binding also
 * accepts while another export is suspended, such as a progress or streamed
 * output getter. Such an export must not suspend itself; udonclc rejects one
 * that may.
 *
 * UDONCL_PUBLIC(type) marks a file-scope, non-static cl_mem variable as a
 * public Device buffer of the Unity library, named after the variable, whose
 * elements are float, int or long (float[], int[] or long[] in U#):
 *
 *   UDONCL_PUBLIC(float) cl_mem x, y, result;
 *
 * Its clCreateBuffer flags give its direction: CL_MEM_READ_ONLY is written by
 * U#, CL_MEM_WRITE_ONLY is read by U#. The variable must hold the buffer of
 * exactly one allocation context.
 *
 * UDONCL_PROGRAM("name") names the Unity library program the Host belongs
 * to. Write it once, at file scope, in exactly one Host translation unit of
 * the library:
 *
 *   UDONCL_PROGRAM("saxpy_demo");
 *
 * The name must be a C identifier; the Unity importer installs the program
 * under Assets/udoncl-generated/<name>. udonclc rejects a Host without one or
 * with more than one.
 *
 * UDONCL_NOINLINE keeps a Host C function out of line: udonclc inlines every
 * other synchronous Host call, and compiles a call of this function into a
 * jump to its one Udon body and a return from it. It is meant for a large
 * function with many call sites, such as a printf engine. It may also be
 * written on a declaration that precedes the definition in the same
 * translation unit, and it applies in Host link libraries. The Host flags
 * (-fno-inline) give every function Clang's own noinline attribute, so that
 * attribute alone cannot express the request; the annotation does. A marked
 * function must not be recursive, and one that may suspend is kept out of
 * line anyway.
 */
#if defined(__clang__)
#if defined(__has_attribute)
#if !__has_attribute(annotate)
#error "UdonCL requires Clang function annotation support"
#endif
#endif
#define UDONCL_EXPORT __attribute__((annotate("udoncl.export")))
#define UDONCL_EXPORT_WHILE_BUSY                                               \
  __attribute__((annotate("udoncl.export"),                                    \
                 annotate("udoncl.export_while_busy")))
#define UDONCL_PUBLIC(type) __attribute__((annotate("udoncl.public:" #type)))
#define UDONCL_NOINLINE __attribute__((noinline, annotate("udoncl.noinline")))
#define UDONCL_PROGRAM(name)                                                   \
  static const char __udoncl_program[]                                         \
      __attribute__((annotate("udoncl.program"), used)) = name
#else
#define UDONCL_EXPORT
#define UDONCL_EXPORT_WHILE_BUSY
#define UDONCL_PUBLIC(type)
#define UDONCL_NOINLINE
#define UDONCL_PROGRAM(name) extern const char __udoncl_program_unused[]
#endif

#endif
