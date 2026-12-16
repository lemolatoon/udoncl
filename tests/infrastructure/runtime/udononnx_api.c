/* Behavior of the UdonONNX session API (udononnxruntime.h) on the native
 * OpenCL runtime. The generated binding of the Host's model is stubbed: its
 * run copies the bound input to the bound output, and its dispose can be made
 * to fail. */
#include <CL/cl.h>
#include <stddef.h>
#include <string.h>
#include <VRC/Runtime/OpenCL/Backend.h>
#include <udononnxruntime_internal.h>

#define EXPECT(condition)                                                      \
  do {                                                                         \
    if (!(condition))                                                          \
      return __LINE__;                                                         \
  } while (0)

int udononnx_api_conformance(void);

/* Model "copy": input "x" and output "y", float32 [2, 2]. Model "dynamic":
 * input "mask" [2, d] with a dynamic dimension d of bound 8, and output "y".
 * A model's graph id is its registry index, so "dynamic" has graph id 0
 * alone and 1 after "copy". */
static const int64_t static_dimensions[2] = {2, 2};
static const int64_t dynamic_dimensions[2] = {2, -1};
static const int64_t dynamic_bounds[2] = {0, 8};
static const udononnxTensorMetadata_t copy_inputs[1] = {
    {"x", UDONCL_DATA_FLOAT32, 2, static_dimensions, 0}};
static const udononnxTensorMetadata_t copy_outputs[1] = {
    {"y", UDONCL_DATA_FLOAT32, 2, static_dimensions, 0}};
static const udononnxTensorMetadata_t dynamic_inputs[1] = {
    {"mask", UDONCL_DATA_FLOAT32, 2, dynamic_dimensions, dynamic_bounds}};
static const udononnxModel_t copy_model = {"copy",       0, copy_inputs, 1,
                                           copy_outputs, 1};
static const udononnxModel_t dynamic_model = {
    "dynamic", 1, dynamic_inputs, 1, copy_outputs, 1};
static const udononnxModel_t lone_dynamic_model = {
    "dynamic", 0, dynamic_inputs, 1, copy_outputs, 1};

/* The registry the stubbed Host links: one model, or both. */
static const udononnxModel_t *models[2] = {&copy_model, &dynamic_model};
static size_t model_count = 1;

/* The generated binding of each graph, indexed by its registry index. */
static cl_mem bound_inputs[2];
static cl_mem bound_outputs[2];
#define bound_input bound_inputs[0]
#define bound_output bound_outputs[0]
/* The extent and pitch of the dynamic axis of the last bind. */
static int32_t bound_extent = -1;
static int32_t bound_pitch = -1;
static int creates;
static int disposes;
static udononnxStatus_t dispose_status = UDONONNX_STATUS_SUCCESS;

/* The registry index of a listed graph id, or -1. */
static int graph_slot(uint32_t graph_id) {
  size_t index;
  for (index = 0; index < model_count; ++index)
    if (models[index]->graph_id == graph_id)
      return (int)index;
  return -1;
}

size_t udononnxGeneratedGetModelCount(void) { return model_count; }

udononnxStatus_t udononnxGeneratedGetModel(size_t index,
                                           const udononnxModel_t **model) {
  if (!model || index >= model_count)
    return UDONONNX_STATUS_INVALID_VALUE;
  *model = models[index];
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t udononnxGeneratedCreate(uint32_t graph_id,
                                         cl_command_queue queue) {
  if (graph_slot(graph_id) < 0 || !queue)
    return UDONONNX_STATUS_INVALID_VALUE;
  ++creates;
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t udononnxGeneratedBindMemory(uint32_t graph_id, uint32_t output,
                                             uint32_t index, cl_mem memory,
                                             int32_t extent, int32_t pitch) {
  int slot = graph_slot(graph_id);
  if (slot < 0 || index != 0)
    return UDONONNX_STATUS_INVALID_VALUE;
  bound_extent = extent;
  bound_pitch = pitch;
  if (output)
    bound_outputs[slot] = memory;
  else
    bound_inputs[slot] = memory;
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t udononnxGeneratedRun(uint32_t graph_id, cl_command_queue queue,
                                      cl_event *completion) {
  int slot = graph_slot(graph_id);
  if (slot < 0 || !completion)
    return UDONONNX_STATUS_INVALID_VALUE;
  if (!bound_inputs[slot] || !bound_outputs[slot])
    return UDONONNX_STATUS_MISSING_BINDING;
  return clEnqueueCopyBuffer(queue, bound_inputs[slot], bound_outputs[slot], 0,
                             0, 4 * sizeof(float), 0, 0,
                             completion) == CL_SUCCESS
             ? UDONONNX_STATUS_SUCCESS
             : UDONONNX_STATUS_OPENCL_ERROR;
}

udononnxStatus_t udononnxGeneratedDispose(uint32_t graph_id) {
  int slot = graph_slot(graph_id);
  if (slot < 0)
    return UDONONNX_STATUS_INVALID_VALUE;
  ++disposes;
  bound_inputs[slot] = 0;
  bound_outputs[slot] = 0;
  return dispose_status;
}

size_t udoncl_cl_buffer_limit(void) { return 1024 * 1024; }

int udoncl_cl_gather_profile(const char *name,
                             struct udoncl_cl_gather_profile *profile) {
  (void)name;
  (void)profile;
  return 0;
}

int udoncl_cl_draw_gather(uint32_t kernel, const unsigned char *const *inputs,
                          size_t input_count, size_t bytes,
                          const unsigned char *scalars, size_t scalar_bytes,
                          unsigned char *output) {
  (void)kernel;
  (void)inputs;
  (void)input_count;
  (void)bytes;
  (void)scalars;
  (void)scalar_bytes;
  (void)output;
  return 0;
}

int udoncl_cl_source_matches(const char *source, size_t length) {
  (void)source;
  (void)length;
  return 0;
}

int udoncl_cl_kernel_matches(const char *name) {
  (void)name;
  return 0;
}

int udoncl_cl_draw(uint32_t buffer, uint32_t generation,
                   const unsigned char scalar[4], unsigned char result[4]) {
  (void)buffer;
  (void)generation;
  (void)scalar;
  (void)result;
  return 0;
}

int main(void) {
  cl_platform_id platform;
  cl_device_id device;
  cl_context context, other_context;
  cl_command_queue queue, other_queue;
  cl_mem input, output;
  cl_int error;
  udononnxSession_t *session = 0, *second = 0;
  udononnxSession_t *foreign = (udononnxSession_t *)&copy_model;
  const float source[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  float result[4] = {0};
  const int64_t dims[2] = {2, 2};
  const int64_t wrong_dims[2] = {2, 3};
  const int64_t larger_buffer[2] = {2, 4};
  const int64_t smaller_buffer[2] = {2, 1};
  const int64_t mask_dims[2] = {2, 5};
  const int64_t empty_mask[2] = {2, 0};
  const int64_t full_mask[2] = {2, 8};
  const int64_t long_mask[2] = {2, 9};
  const int64_t negative_mask[2] = {2, -1};
  const int64_t mask_pitch[2] = {2, 8};
  const int64_t mask_wide[2] = {3, 8};
  const int64_t mask_short[2] = {2, 4};
  int conformance = udononnx_api_conformance();
  if (conformance)
    return 1000 + conformance;

  EXPECT(clGetPlatformIDs(1, &platform, 0) == CL_SUCCESS);
  EXPECT(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) ==
         CL_SUCCESS);
  context = clCreateContext(0, 1, &device, 0, 0, &error);
  EXPECT(context && error == CL_SUCCESS);
  other_context = clCreateContext(0, 1, &device, 0, 0, &error);
  EXPECT(other_context && error == CL_SUCCESS);
  queue = clCreateCommandQueue(context, device, 0, &error);
  EXPECT(queue && error == CL_SUCCESS);
  other_queue = clCreateCommandQueue(other_context, device, 0, &error);
  EXPECT(other_queue && error == CL_SUCCESS);
  input = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(source), 0, &error);
  EXPECT(input && error == CL_SUCCESS);
  output =
      clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(result), 0, &error);
  EXPECT(output && error == CL_SUCCESS);
  EXPECT(clEnqueueWriteBuffer(queue, input, CL_TRUE, 0, sizeof(source), source,
                              0, 0, 0) == CL_SUCCESS);

  /* Nothing works before CreateSession. */
  EXPECT(udononnxRun(session) == UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(udononnxBindInput(session, "x", input, 2, dims, 0) ==
         UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(udononnxReleaseSession(session) == UDONONNX_STATUS_NOT_INITIALIZED);

  /* CreateSession checks its arguments and allocates without a Device
   * command. */
  EXPECT(udononnxCreateSession(context, queue, "copy", 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxCreateSession(0, queue, "copy", &session) ==
             UDONONNX_STATUS_INVALID_VALUE &&
         !session);
  EXPECT(udononnxCreateSession(context, other_queue, "copy", &session) ==
             UDONONNX_STATUS_CONTEXT_MISMATCH &&
         !session && creates == 0);
  EXPECT(udononnxCreateSession(context, queue, "copy", &session) ==
             UDONONNX_STATUS_SUCCESS &&
         session && creates == 1);

  /* A Host has one live session. */
  second = session;
  EXPECT(udononnxCreateSession(context, queue, "copy", &second) ==
             UDONONNX_STATUS_INVALID_STATE &&
         !second && creates == 1);
  EXPECT(udononnxRun(foreign) == UDONONNX_STATUS_INVALID_VALUE);

  /* Every graph input and output is bound before Run. */
  EXPECT(udononnxRun(session) == UDONONNX_STATUS_MISSING_BINDING);

  /* Binds name a graph tensor of the right direction, rank and dimensions. */
  EXPECT(udononnxBindInput(session, "z", input, 2, dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(session, "y", input, 2, dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindOutput(session, "x", output, 2, dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(session, 0, input, 2, dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(session, "x", 0, 2, dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(session, "x", input, 1, dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(session, "x", input, 2, 0, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(session, "x", input, 2, wrong_dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(!bound_input);

  /* A buffer larger than the tensor on a static axis is not supported, and
   * one smaller than the tensor is invalid. */
  EXPECT(udononnxBindInput(session, "x", input, 2, dims, larger_buffer) ==
         UDONONNX_STATUS_NOT_SUPPORTED);
  EXPECT(udononnxBindInput(session, "x", input, 2, dims, smaller_buffer) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(!bound_input);

  /* buffer_dims equal to dims is the tensor itself. */
  EXPECT(udononnxBindInput(session, "x", input, 2, dims, dims) ==
             UDONONNX_STATUS_SUCCESS &&
         bound_input == input && bound_extent == 0 && bound_pitch == 0);
  EXPECT(udononnxRun(session) == UDONONNX_STATUS_MISSING_BINDING);
  EXPECT(udononnxBindOutput(session, "y", output, 2, dims, 0) ==
             UDONONNX_STATUS_SUCCESS &&
         bound_output == output);

  /* Run enqueues the graph on the session queue and returns; a later
   * command on that queue observes the output. */
  EXPECT(udononnxRun(session) == UDONONNX_STATUS_SUCCESS);
  EXPECT(clEnqueueReadBuffer(queue, output, CL_TRUE, 0, sizeof(result), result,
                             0, 0, 0) == CL_SUCCESS);
  EXPECT(memcmp(result, source, sizeof(result)) == 0);

  /* Release forgets the bound buffers, which stay the caller's. */
  EXPECT(udononnxReleaseSession(session) == UDONONNX_STATUS_SUCCESS &&
         disposes == 1 && !bound_input && !bound_output);
  EXPECT(udononnxRun(session) == UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(udononnxReleaseSession(session) == UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(clEnqueueWriteBuffer(queue, input, CL_TRUE, 0, sizeof(source), source,
                              0, 0, 0) == CL_SUCCESS);

  /* Create after Release gives a new session that binds again. */
  EXPECT(udononnxCreateSession(context, queue, "copy", &session) ==
             UDONONNX_STATUS_SUCCESS &&
         creates == 2);
  EXPECT(udononnxRun(session) == UDONONNX_STATUS_MISSING_BINDING);

  /* Release returns the status of releasing the session's buffers and
   * leaves the session released either way. */
  dispose_status = UDONONNX_STATUS_OPENCL_ERROR;
  EXPECT(udononnxReleaseSession(session) == UDONONNX_STATUS_OPENCL_ERROR &&
         disposes == 2);
  dispose_status = UDONONNX_STATUS_SUCCESS;
  EXPECT(udononnxRun(session) == UDONONNX_STATUS_NOT_INITIALIZED);

  /* A dimension the model bounds takes any extent from 0 to its bound, and
   * the binding passes it with its pitch (the extent for NULL buffer_dims). */
  models[0] = &lone_dynamic_model;
  EXPECT(udononnxCreateSession(context, queue, "dynamic", &session) ==
         UDONONNX_STATUS_SUCCESS);
  EXPECT(udononnxBindInput(session, "mask", input, 2, mask_dims, 0) ==
             UDONONNX_STATUS_SUCCESS &&
         bound_input == input && bound_extent == 5 && bound_pitch == 5);
  EXPECT(udononnxBindInput(session, "mask", input, 2, empty_mask, 0) ==
             UDONONNX_STATUS_SUCCESS &&
         bound_extent == 0 && bound_pitch == 0);
  EXPECT(udononnxBindInput(session, "mask", input, 2, full_mask, 0) ==
             UDONONNX_STATUS_SUCCESS &&
         bound_extent == 8 && bound_pitch == 8);
  /* A buffer larger on the dynamic axis gives that axis's pitch. */
  EXPECT(udononnxBindInput(session, "mask", input, 2, mask_dims, mask_pitch) ==
             UDONONNX_STATUS_SUCCESS &&
         bound_extent == 5 && bound_pitch == 8);
  /* An extent beyond the bound or negative, and a buffer smaller than the
   * tensor are invalid; a larger static axis is not supported. */
  bound_input = 0;
  EXPECT(udononnxBindInput(session, "mask", input, 2, long_mask, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(session, "mask", input, 2, negative_mask, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(session, "mask", input, 2, mask_dims, mask_short) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(session, "mask", input, 2, mask_dims, mask_wide) ==
         UDONONNX_STATUS_NOT_SUPPORTED);
  EXPECT(!bound_input);
  EXPECT(udononnxReleaseSession(session) == UDONONNX_STATUS_SUCCESS);
  models[0] = &copy_model;

  /* CreateSession names the model by the name the build gave it; another
   * name, a model of another Host and no name are invalid. */
  EXPECT(udononnxCreateSession(context, queue, 0, &session) ==
             UDONONNX_STATUS_INVALID_VALUE &&
         !session);
  EXPECT(udononnxCreateSession(context, queue, "missing", &session) ==
             UDONONNX_STATUS_INVALID_VALUE &&
         !session);
  EXPECT(udononnxCreateSession(context, queue, "dynamic", &session) ==
             UDONONNX_STATUS_INVALID_VALUE &&
         !session);
  EXPECT(udononnxCreateSession(context, queue, "cop", &session) ==
             UDONONNX_STATUS_INVALID_VALUE &&
         !session);

  /* A Host with several models has one live session per model; each binds
   * and runs its own graph. */
  model_count = 2;
  EXPECT(udononnxCreateSession(context, queue, "copy", &session) ==
         UDONONNX_STATUS_SUCCESS);
  EXPECT(udononnxCreateSession(context, queue, "dynamic", &second) ==
             UDONONNX_STATUS_SUCCESS &&
         second && second != session);
  {
    udononnxSession_t *third = session;
    EXPECT(udononnxCreateSession(context, queue, "dynamic", &third) ==
               UDONONNX_STATUS_INVALID_STATE &&
           !third);
  }
  EXPECT(udononnxBindInput(session, "mask", input, 2, mask_dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(second, "x", input, 2, dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindInput(session, "x", input, 2, dims, 0) ==
             UDONONNX_STATUS_SUCCESS &&
         bound_inputs[0] == input && !bound_inputs[1]);
  EXPECT(udononnxBindOutput(session, "y", output, 2, dims, 0) ==
         UDONONNX_STATUS_SUCCESS);
  EXPECT(udononnxRun(second) == UDONONNX_STATUS_MISSING_BINDING);
  /* The entries udonclc resolves name the session's model; a session of
   * another model, or no model, is invalid. */
  EXPECT(udononnxBindInputAt(second, 0, 0, input, 2, mask_dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxBindOutputAt(session, 1, 0, output, 2, dims, 0) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxRunAt(session, 1) == UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxRunAt(session, -1) == UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxRunAt(session, UDONONNX_MAX_MODELS) ==
         UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxReleaseSessionAt(second, 0) == UDONONNX_STATUS_INVALID_VALUE);
  EXPECT(udononnxRunAt(second, 1) == UDONONNX_STATUS_MISSING_BINDING);
  EXPECT(udononnxBindInputAt(second, 1, 0, input, 2, mask_dims, 0) ==
             UDONONNX_STATUS_SUCCESS &&
         bound_inputs[1] == input);
  bound_inputs[1] = 0;
  EXPECT(udononnxBindInput(second, "mask", input, 2, mask_dims, 0) ==
             UDONONNX_STATUS_SUCCESS &&
         bound_inputs[1] == input);
  memset(result, 0, sizeof(result));
  EXPECT(clEnqueueWriteBuffer(queue, output, CL_TRUE, 0, sizeof(result), result,
                              0, 0, 0) == CL_SUCCESS);
  EXPECT(udononnxRun(session) == UDONONNX_STATUS_SUCCESS);
  EXPECT(clEnqueueReadBuffer(queue, output, CL_TRUE, 0, sizeof(result), result,
                             0, 0, 0) == CL_SUCCESS);
  EXPECT(memcmp(result, source, sizeof(result)) == 0);
  /* Releasing one session leaves the other live. */
  EXPECT(udononnxReleaseSession(second) == UDONONNX_STATUS_SUCCESS &&
         !bound_inputs[1] && bound_inputs[0] == input);
  EXPECT(udononnxRun(second) == UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(udononnxRun(session) == UDONONNX_STATUS_SUCCESS);
  EXPECT(udononnxReleaseSession(session) == UDONONNX_STATUS_SUCCESS);
  model_count = 1;

  /* A registry whose model's graph id is not its index is not a Host's. */
  models[0] = &dynamic_model;
  EXPECT(udononnxCreateSession(context, queue, "dynamic", &session) ==
             UDONONNX_STATUS_INVALID_STATE &&
         !session);
  models[0] = &copy_model;

  EXPECT(clReleaseMemObject(output) == CL_SUCCESS);
  EXPECT(clReleaseMemObject(input) == CL_SUCCESS);
  EXPECT(clReleaseCommandQueue(other_queue) == CL_SUCCESS);
  EXPECT(clReleaseCommandQueue(queue) == CL_SUCCESS);
  EXPECT(clReleaseContext(other_context) == CL_SUCCESS);
  EXPECT(clReleaseContext(context) == CL_SUCCESS);
  return 0;
}
