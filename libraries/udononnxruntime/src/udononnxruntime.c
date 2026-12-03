#include "udononnxruntime_internal.h"

static int udononnxStringEqual(const char *left, const char *right) {
  if (!left || !right)
    return 0;
  while (*left && *left == *right) {
    ++left;
    ++right;
  }
  return *left == *right;
}

/* The index of the graph tensor `name` among `count`, or -1. */
static int udononnxFindTensor(const udononnxTensorMetadata_t *metadata,
                              size_t count, const char *name) {
  size_t index;
  if (!metadata || !name)
    return -1;
  for (index = 0; index < count; ++index)
    if (udononnxStringEqual(metadata[index].name, name))
      return (int)index;
  return -1;
}

size_t udononnxGetModelCount(void) { return udononnxGeneratedGetModelCount(); }

udononnxStatus_t udononnxGetModel(size_t index, const udononnxModel_t **model) {
  if (!model)
    return UDONONNX_STATUS_INVALID_VALUE;
  *model = 0;
  if (index >= udononnxGeneratedGetModelCount())
    return UDONONNX_STATUS_INVALID_VALUE;
  return udononnxGeneratedGetModel(index, model);
}

/* The UdonONNX sessions (udononnxruntime.h). The models are compiled into
 * the Host, so a Host has one session object per model of its registry;
 * Create hands it out while it is not live. The buffers it binds are kept
 * by the generated binding (udononnxGeneratedBindMemory), which the
 * generated run reads. */
struct udononnxSession {
  const udononnxModel_t *model;
  cl_context context;
  cl_command_queue queue;
  uint32_t live;
};

static udononnxSession_t udononnx_sessions[UDONONNX_MAX_MODELS];

/* NOT_INITIALIZED for a session that is not live (or none), INVALID_VALUE
 * for a pointer that is not a session of this Host; on success `model` is
 * the index of its model. */
static udononnxStatus_t udononnxFindSession(const udononnxSession_t *session,
                                            int *model) {
  int index;
  if (!session)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  for (index = 0; index < UDONONNX_MAX_MODELS; ++index)
    if (session == &udononnx_sessions[index]) {
      *model = index;
      return session->live ? UDONONNX_STATUS_SUCCESS
                           : UDONONNX_STATUS_NOT_INITIALIZED;
    }
  return UDONONNX_STATUS_INVALID_VALUE;
}

/* As udononnxFindSession, for a session that must be one of model
 * `model`. */
static udononnxStatus_t udononnxCheckSession(const udononnxSession_t *session,
                                             int model) {
  if (!session)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  if (model < 0 || model >= UDONONNX_MAX_MODELS ||
      session != &udononnx_sessions[model])
    return UDONONNX_STATUS_INVALID_VALUE;
  return session->live ? UDONONNX_STATUS_SUCCESS
                       : UDONONNX_STATUS_NOT_INITIALIZED;
}

udononnxStatus_t udononnxCreateSessionAt(cl_context context,
                                         cl_command_queue queue, size_t index,
                                         udononnxSession_t **session) {
  const udononnxModel_t *model = 0;
  cl_context queue_context = 0;
  udononnxStatus_t status;
  if (!session)
    return UDONONNX_STATUS_INVALID_VALUE;
  *session = 0;
  if (!context || !queue || index >= udononnxGetModelCount())
    return UDONONNX_STATUS_INVALID_VALUE;
  if (index >= UDONONNX_MAX_MODELS)
    return UDONONNX_STATUS_NOT_SUPPORTED;
  if (udononnx_sessions[index].live)
    return UDONONNX_STATUS_INVALID_STATE;
  if (clGetCommandQueueInfo(queue, CL_QUEUE_CONTEXT, sizeof(queue_context),
                            &queue_context, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  if (queue_context != context)
    return UDONONNX_STATUS_CONTEXT_MISMATCH;
  status = udononnxGetModel(index, &model);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  if (model->graph_id != index)
    return UDONONNX_STATUS_INVALID_STATE;
  status = udononnxGeneratedCreate((uint32_t)index, queue);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  udononnx_sessions[index].model = model;
  udononnx_sessions[index].context = context;
  udononnx_sessions[index].queue = queue;
  udononnx_sessions[index].live = 1;
  *session = &udononnx_sessions[index];
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t udononnxCreateSession(cl_context context,
                                       cl_command_queue queue,
                                       const char *model,
                                       udononnxSession_t **session) {
  size_t index;
  size_t count = udononnxGetModelCount();
  const udononnxModel_t *listed = 0;
  if (session)
    *session = 0;
  /* Built for Udon, the constant name is resolved at compile time and this
   * lookup is never reached (udononnxCreateSessionAt). */
  for (index = 0; model && index < count; ++index)
    if (udononnxGetModel(index, &listed) == UDONONNX_STATUS_SUCCESS &&
        udononnxStringEqual(listed->name, model))
      return udononnxCreateSessionAt(context, queue, index, session);
  return UDONONNX_STATUS_INVALID_VALUE;
}

static udononnxStatus_t udononnxBindAt(udononnxSession_t *session, int model,
                                       uint32_t output, int index,
                                       cl_mem memory, int rank,
                                       const int64_t *dims,
                                       const int64_t *buffer_dims) {
  const udononnxTensorMetadata_t *metadata;
  size_t count;
  uint32_t axis;
  int dynamic_axis = -1;
  int64_t extent = 0;
  int64_t pitch = 0;
  udononnxStatus_t status = udononnxCheckSession(session, model);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  count = output ? session->model->output_count : session->model->input_count;
  if (index < 0 || (size_t)index >= count || !memory)
    return UDONONNX_STATUS_INVALID_VALUE;
  metadata =
      output ? &session->model->outputs[index] : &session->model->inputs[index];
  if (rank < 0 || (uint32_t)rank != metadata->rank || (rank && !dims))
    return UDONONNX_STATUS_INVALID_VALUE;
  /* A static dimension is the model's. A dimension the model leaves
   * dynamic (-1) takes any extent from 0 to its bound; the run reads the
   * extent from this binding. */
  for (axis = 0; axis < metadata->rank; ++axis) {
    if (metadata->dimensions[axis] < 0) {
      if (!metadata->dimension_bounds || dims[axis] < 0 ||
          dims[axis] > metadata->dimension_bounds[axis])
        return UDONONNX_STATUS_INVALID_VALUE;
      dynamic_axis = (int)axis;
      continue;
    }
    if (dims[axis] != metadata->dimensions[axis])
      return UDONONNX_STATUS_INVALID_VALUE;
  }
  /* buffer_dims is the layout of the buffer, as the shape of the OrtValue a
   * shared-buffer binding allocates; NULL is `dims`. It is never smaller
   * than the tensor, and only the dynamic axis may be larger: its extent
   * is the pitch of that axis in the buffer, and the tensor is the leading
   * block. A larger static axis is not supported. */
  if (buffer_dims)
    for (axis = 0; axis < metadata->rank; ++axis) {
      if (buffer_dims[axis] < dims[axis])
        return UDONONNX_STATUS_INVALID_VALUE;
      if (buffer_dims[axis] != dims[axis] && (int)axis != dynamic_axis)
        return UDONONNX_STATUS_NOT_SUPPORTED;
    }
  if (dynamic_axis >= 0) {
    extent = dims[dynamic_axis];
    pitch = buffer_dims ? buffer_dims[dynamic_axis] : extent;
    if (pitch > INT32_MAX)
      return UDONONNX_STATUS_NOT_SUPPORTED;
  }
  return udononnxGeneratedBindMemory((uint32_t)model, output, (uint32_t)index,
                                     memory, (int32_t)extent, (int32_t)pitch);
}

udononnxStatus_t udononnxBindInputAt(udononnxSession_t *session, int model,
                                     int index, cl_mem memory, int rank,
                                     const int64_t *dims,
                                     const int64_t *buffer_dims) {
  return udononnxBindAt(session, model, 0, index, memory, rank, dims,
                        buffer_dims);
}

udononnxStatus_t udononnxBindOutputAt(udononnxSession_t *session, int model,
                                      int index, cl_mem memory, int rank,
                                      const int64_t *dims,
                                      const int64_t *buffer_dims) {
  return udononnxBindAt(session, model, 1, index, memory, rank, dims,
                        buffer_dims);
}

udononnxStatus_t udononnxBindInput(udononnxSession_t *session, const char *name,
                                   cl_mem memory, int rank, const int64_t *dims,
                                   const int64_t *buffer_dims) {
  int model = 0;
  int index;
  udononnxStatus_t status = udononnxFindSession(session, &model);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  index = udononnxFindTensor(session->model->inputs,
                             session->model->input_count, name);
  if (index < 0)
    return UDONONNX_STATUS_INVALID_VALUE;
  return udononnxBindInputAt(session, model, index, memory, rank, dims,
                             buffer_dims);
}

udononnxStatus_t udononnxBindOutput(udononnxSession_t *session,
                                    const char *name, cl_mem memory, int rank,
                                    const int64_t *dims,
                                    const int64_t *buffer_dims) {
  int model = 0;
  int index;
  udononnxStatus_t status = udononnxFindSession(session, &model);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  index = udononnxFindTensor(session->model->outputs,
                             session->model->output_count, name);
  if (index < 0)
    return UDONONNX_STATUS_INVALID_VALUE;
  return udononnxBindOutputAt(session, model, index, memory, rank, dims,
                              buffer_dims);
}

udononnxStatus_t udononnxRunAt(udononnxSession_t *session, int model) {
  cl_event completion = 0;
  udononnxStatus_t status = udononnxCheckSession(session, model);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  /* The run is on the in-order queue: nothing waits for its completion
   * marker, which is released right away. */
  status = udononnxGeneratedRun((uint32_t)model, session->queue, &completion);
  if (completion && clReleaseEvent(completion) != CL_SUCCESS &&
      status == UDONONNX_STATUS_SUCCESS)
    status = UDONONNX_STATUS_OPENCL_ERROR;
  return status;
}

udononnxStatus_t udononnxRun(udononnxSession_t *session) {
  int model = 0;
  udononnxStatus_t status = udononnxFindSession(session, &model);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  return udononnxRunAt(session, model);
}

udononnxStatus_t udononnxReleaseSessionAt(udononnxSession_t *session,
                                          int model) {
  udononnxStatus_t status = udononnxCheckSession(session, model);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxGeneratedDispose((uint32_t)model);
  session->model = 0;
  session->context = 0;
  session->queue = 0;
  session->live = 0;
  return status;
}

udononnxStatus_t udononnxReleaseSession(udononnxSession_t *session) {
  int model = 0;
  udononnxStatus_t status = udononnxFindSession(session, &model);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  return udononnxReleaseSessionAt(session, model);
}
