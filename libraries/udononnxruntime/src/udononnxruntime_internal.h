#ifndef UDONONNXRUNTIME_INTERNAL_H
#define UDONONNXRUNTIME_INTERNAL_H

/* The internal surface of the UdonONNX runtime library: the model registry
 * and the generated dispatchers the linked model Host supplies, which the
 * session API (udononnxruntime.h) is built on. It is installed next to the
 * runtime sources, not as a public header. */

#include <stddef.h>
#include <udoncl/device_memory.h>
#include <udononnxruntime.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A graph input or output of the model. A -1 dimension is dynamic (an
 * axis of a bounded dimension, at most one per tensor) and requires a
 * positive value at the matching position in dimension_bounds: the largest
 * extent that axis takes.
 * The layout is UDONCL_UDON_ABI_ONNX_TENSOR_METADATA_* (the generated model
 * registry). */
typedef struct udononnxTensorMetadata {
  const char *name;
  udonclDataType_t data_type;
  uint32_t rank;
  const int64_t *dimensions;
  const int64_t *dimension_bounds;
} udononnxTensorMetadata_t;

typedef struct udononnxModel {
  const char *name;
  uint32_t graph_id;
  const udononnxTensorMetadata_t *inputs;
  size_t input_count;
  const udononnxTensorMetadata_t *outputs;
  size_t output_count;
} udononnxModel_t;

/* The model registry of the linked model Host. */
size_t udononnxGeneratedGetModelCount(void);
udononnxStatus_t udononnxGeneratedGetModel(size_t index,
                                           const udononnxModel_t **model);
size_t udononnxGetModelCount(void);
udononnxStatus_t udononnxGetModel(size_t index, const udononnxModel_t **model);

/* These generated, whole-program-visible dispatchers are supplied by the
 * linked model host. They dispatch graph_id with direct calls; they are not a
 * public model-specific API or an external execution plan.
 *
 * Create allocates the Device buffers the session owns on `queue` and
 * enqueues nothing. BindMemory keeps the cl_mem a UdonONNX session binds to
 * graph input (output = 0) or output (output = 1) `index`, or forgets it for
 * a null memory; for a tensor with a dynamic axis it also keeps that axis's
 * extent and its pitch in the buffer (0 otherwise), and a pitch beyond the
 * largest extent of the dimension is UDONONNX_STATUS_NOT_SUPPORTED. Run
 * runs the graph on the bound buffers on `queue` and
 * enqueues a marker that reports completion. Dispose releases the session's
 * buffers and forgets every bound one. */
udononnxStatus_t udononnxGeneratedCreate(uint32_t graph_id,
                                         cl_command_queue queue);
udononnxStatus_t udononnxGeneratedBindMemory(uint32_t graph_id, uint32_t output,
                                             uint32_t index, cl_mem memory,
                                             int32_t extent, int32_t pitch);
udononnxStatus_t udononnxGeneratedRun(uint32_t graph_id, cl_command_queue queue,
                                      cl_event *completion);
udononnxStatus_t udononnxGeneratedDispose(uint32_t graph_id);

/* The most models a Host has: one session slot each. */
#define UDONONNX_MAX_MODELS 8

/* The entries below name the model a session runs by its index in the
 * registry, which is also its graph_id, and pass it to the generated
 * dispatchers as given: building for Udon, udonclc resolves the model of
 * every session at compile time, so each dispatch is a direct call of that
 * model's code. A session that is not the model's is
 * UDONONNX_STATUS_INVALID_VALUE. */

/* Creates the session of model `index` of the registry. Building for Udon,
 * udonclc folds the constant model name of every udononnxCreateSession call
 * to this index. */
udononnxStatus_t udononnxCreateSessionAt(cl_context context,
                                         cl_command_queue queue, size_t index,
                                         udononnxSession_t **session);

/* The UdonONNX session bind of graph input or output `index` of model
 * `model`. Building for Udon, udonclc folds the constant tensor name of
 * every udononnxBindInput and udononnxBindOutput call to this index. */
udononnxStatus_t udononnxBindInputAt(udononnxSession_t *session, int model,
                                     int index, cl_mem memory, int rank,
                                     const int64_t *dims,
                                     const int64_t *buffer_dims);
udononnxStatus_t udononnxBindOutputAt(udononnxSession_t *session, int model,
                                      int index, cl_mem memory, int rank,
                                      const int64_t *dims,
                                      const int64_t *buffer_dims);

/* udononnxRun and udononnxReleaseSession of a session of model `model`. */
udononnxStatus_t udononnxRunAt(udononnxSession_t *session, int model);
udononnxStatus_t udononnxReleaseSessionAt(udononnxSession_t *session,
                                          int model);

#ifdef __cplusplus
}
#endif

#endif
