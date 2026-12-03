#ifndef UDONONNXRUNTIME_H
#define UDONONNXRUNTIME_H

/* UdonONNX: run the ONNX model a Host was built with on Device buffers the
 * Host owns. The API mirrors the ONNX Runtime C API 1.32 (OrtApi in
 * onnxruntime_c_api.h) after the Ort -> udononnx substitution:
 *
 *   udononnxCreateSession  CreateSession
 *   udononnxBindInput      CreateIoBinding + BindInput
 *   udononnxBindOutput     CreateIoBinding + BindOutput
 *   udononnxRun            RunWithBinding
 *   udononnxReleaseSession ReleaseSession
 *
 * docs/architecture/operator-ownership.md lists where it deviates: the model
 * is compiled into the Host and named instead of a model path (no
 * environment or options, and one live session per model), the session owns
 * its binding, a
 * tensor is a cl_mem with a rank and dimensions whose element type is the
 * model's, every call returns a udononnxStatus_t, and Run returns once the
 * graph is enqueued on the session's in-order queue. */

#include <CL/cl.h>
#include <stdint.h>
#include <udoncl/onnx_types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct udononnxSession udononnxSession_t;

/* Creates the session of the Host's model `model` on `context` and `queue`.
 * `model` names a model the build compiled into the Host
 * (udoncl_add_onnx_host_library MODEL <name> <model.onnx>; MODEL
 * <model.onnx> names it by the target), another name is
 * UDONONNX_STATUS_INVALID_VALUE. Create allocates the Device buffers the
 * session owns and enqueues nothing; the model weights are compiled into the
 * Host. A model has one live session: a second Create before Release is
 * UDONONNX_STATUS_INVALID_STATE. Building for Udon, `model` must be a
 * compile-time constant string, which udonclc resolves to the model. */
udononnxStatus_t udononnxCreateSession(cl_context context,
                                       cl_command_queue queue,
                                       const char *model,
                                       udononnxSession_t **session);

/* Binds `memory` (owned by the caller) to the graph input or output `name`.
 * `rank` and the static `dims` must be the model's; a dimension the model
 * bounds (DIMENSION_BOUNDS) takes any extent from 0 to its bound, which the
 * next Run uses (bind every such tensor again when it changes). Bind copies
 * the dimensions it is given. `buffer_dims` is the layout of the buffer
 * (NULL is `dims`): it is never smaller than `dims` and may be larger only
 * on the dynamic axis, whose pitch it then is; the tensor is the leading
 * block and Run leaves the rest of the buffer undefined. A larger static
 * axis is UDONONNX_STATUS_NOT_SUPPORTED, an extent beyond the bound or a
 * smaller buffer UDONONNX_STATUS_INVALID_VALUE. Building for Udon, `name`
 * must be a compile-time constant, every graph input and output must be
 * bound, and each to exactly one buffer. Two tensors with elements share a
 * buffer only when the output is Concat(input, ...) along the bounded axis
 * and both are bound with the same layout (in-place Concat): the input is
 * then the leading block of the output and a run writes only the rest. */
udononnxStatus_t udononnxBindInput(udononnxSession_t *session, const char *name,
                                   cl_mem memory, int rank, const int64_t *dims,
                                   const int64_t *buffer_dims);
udononnxStatus_t udononnxBindOutput(udononnxSession_t *session,
                                    const char *name, cl_mem memory, int rank,
                                    const int64_t *dims,
                                    const int64_t *buffer_dims);

/* Runs the graph on the bound buffers: it returns once the run is enqueued
 * on the session's in-order queue, so every later command on that queue
 * observes the outputs. UDONONNX_STATUS_MISSING_BINDING while a graph input
 * or output is unbound; UDONONNX_STATUS_INVALID_VALUE when the bound extents
 * disagree on a bounded dimension (a present that is not past + 1) or one
 * buffer holds an in-place Concat pair with two different pitches. */
udononnxStatus_t udononnxRun(udononnxSession_t *session);

/* Releases the Device buffers the session owns and forgets the bound ones.
 * A new session may be created afterwards. */
udononnxStatus_t udononnxReleaseSession(udononnxSession_t *session);

#ifdef __cplusplus
}
#endif

#endif
