#include "../support/FixtureABI.h"
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>
#include <udononnxruntime.h>

UDONCL_PROGRAM("native_bounded_kv");

enum {
  PITCH = 9,
  QUERY_WORDS = 4 * 8,
  KV_WORDS = 2 * 8,
  CACHE_WORDS = KV_WORDS * PITCH,
  MASK_WORDS = PITCH * 2,
  HEADER_WORDS = 4,
  INPUT_WORDS =
      HEADER_WORDS + QUERY_WORDS + 2 * KV_WORDS + MASK_WORDS + 2 * CACHE_WORDS,
  OUTPUT_WORDS = QUERY_WORDS + 2 * CACHE_WORDS,
  DENSE_CASES = 8,
  ALIAS_CASES = 15,
  CASES = DENSE_CASES + ALIAS_CASES + 1,
#if KV_VARIANT == 1
  FIRST_CASE = DENSE_CASES,
  RUNS = ALIAS_CASES,
#elif KV_VARIANT == 2
  FIRST_CASE = CASES - 1,
  RUNS = 1,
#else
  FIRST_CASE = 0,
  RUNS = DENSE_CASES,
#endif
};

static uint32_t inputs[CASES * INPUT_WORDS];
static uint32_t results[RUNS * OUTPUT_WORDS];
static cl_command_queue queue;
static cl_mem query, key, value, mask, attention;
static cl_mem past_key, past_value, present_key, present_value;
static cl_mem key_cache, value_cache;
static const int64_t query_dims[] = {1, 4, 1, 8};
static const int64_t token_dims[] = {1, 2, 1, 8};
#if KV_VARIANT == 1
static const uint32_t poison = 0x7fc00001;
#endif

UDONCL_EXPORT int32_t fixture_set_input(int32_t port, int32_t index,
                                        uint32_t word) {
  if (port != 0 || index < 0 || index >= CASES * INPUT_WORDS)
    return CL_INVALID_VALUE;
  inputs[index] = word;
  return CL_SUCCESS;
}

UDONCL_EXPORT uint32_t fixture_get_output(int32_t index) {
  return results[index];
}

static int write_input(cl_mem buffer, const uint32_t *words, uint32_t count) {
  return clEnqueueWriteBuffer(queue, buffer, CL_TRUE, 0, count * sizeof(*words),
                              words, 0, 0, 0) == CL_SUCCESS;
}

static int read_output(cl_mem buffer, uint32_t *words, uint32_t count) {
  return clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, count * sizeof(*words),
                             words, 0, 0, 0) == CL_SUCCESS;
}

// Resolve each port call against the named model that owns its session.
static __attribute__((always_inline)) inline int
bind_fixed(udononnxSession_t *session) {
  return udononnxBindInput(session, "query", query, 4, query_dims, 0) == 0 &&
         udononnxBindInput(session, "key", key, 4, token_dims, 0) == 0 &&
         udononnxBindInput(session, "value", value, 4, token_dims, 0) == 0 &&
         udononnxBindOutput(session, "attention", attention, 4, query_dims,
                            0) == 0;
}

static __attribute__((always_inline)) inline int
bind_caches(udononnxSession_t *session, cl_mem old_key, cl_mem old_value,
            cl_mem new_key, cl_mem new_value, int64_t past, int64_t length,
            int64_t past_pitch, int64_t value_pitch, int64_t present_pitch) {
  const int64_t mask_dims[] = {1, past + 1};
  const int64_t mask_storage[] = {1, present_pitch};
  const int64_t past_dims[] = {1, 2, past, 8};
  const int64_t key_storage[] = {1, 2, past_pitch, 8};
  const int64_t value_storage[] = {1, 2, value_pitch, 8};
  const int64_t present_dims[] = {1, 2, length, 8};
  const int64_t present_storage[] = {1, 2, present_pitch, 8};
  return udononnxBindInput(session, "attention_mask", mask, 2, mask_dims,
                           mask_storage) == 0 &&
         udononnxBindInput(session, "past_key", old_key, 4, past_dims,
                           key_storage) == 0 &&
         udononnxBindInput(session, "past_value", old_value, 4, past_dims,
                           value_storage) == 0 &&
         udononnxBindOutput(session, "present_key", new_key, 4, present_dims,
                            present_storage) == 0 &&
         udononnxBindOutput(session, "present_value", new_value, 4,
                            present_dims, present_storage) == 0;
}

static __attribute__((always_inline)) inline int
run_record(udononnxSession_t *session, int32_t index, int alias) {
  const uint32_t *record = inputs + index * INPUT_WORDS;
  uint32_t *result = results + (index - FIRST_CASE) * OUTPUT_WORDS;
  const uint32_t *q = record + HEADER_WORDS;
  const uint32_t *k = q + QUERY_WORDS;
  const uint32_t *v = k + KV_WORDS;
  const uint32_t *m = v + KV_WORDS;
  const uint32_t *old_keys = m + MASK_WORDS;
  const uint32_t *old_values = old_keys + CACHE_WORDS;
  const int64_t past = KV_VARIANT == 2 ? PITCH - 1 : record[1];
  const int64_t past_pitch = KV_VARIANT == 2 ? PITCH - 1 : record[2];
  const int64_t present_pitch = KV_VARIANT == 2 ? PITCH : record[3];
  if (!write_input(query, q, QUERY_WORDS) || !write_input(key, k, KV_WORDS) ||
      !write_input(value, v, KV_WORDS) || !write_input(mask, m, MASK_WORDS))
    return 0;
  if (alias) {
    if (!bind_caches(session, key_cache, value_cache, key_cache, value_cache,
                     past, past + 1, past_pitch, past_pitch, present_pitch))
      return 0;
  } else {
    if (!write_input(past_key, old_keys, CACHE_WORDS) ||
        !write_input(past_value, old_values, CACHE_WORDS) ||
        !bind_caches(session, past_key, past_value, present_key, present_value,
                     past, past + 1, past_pitch, past_pitch, present_pitch))
      return 0;
  }
  return udononnxRun(session) == UDONONNX_STATUS_SUCCESS &&
         read_output(attention, result, QUERY_WORDS) &&
         read_output(alias ? key_cache : present_key, result + QUERY_WORDS,
                     CACHE_WORDS) &&
         read_output(alias ? value_cache : present_value,
                     result + QUERY_WORDS + CACHE_WORDS, CACHE_WORDS);
}

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      return -__LINE__;                                                        \
  } while (0)

#define ALLOCATE(buffer, words)                                                \
  buffer = clCreateBuffer(context, CL_MEM_READ_WRITE,                          \
                          sizeof(uint32_t) * (words), 0, &status);             \
  CHECK(buffer &&status == CL_SUCCESS)

UDONCL_EXPORT int32_t fixture_run(int32_t count) {
  CHECK(count == RUNS);
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  CHECK(clGetPlatformIDs(1, &platform, 0) == CL_SUCCESS);
  CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) ==
        CL_SUCCESS);
  cl_int status;
  cl_context context = clCreateContext(0, 1, &device, 0, 0, &status);
  CHECK(context && status == CL_SUCCESS);
  queue = clCreateCommandQueue(context, device, 0, &status);
  CHECK(queue && status == CL_SUCCESS);
  ALLOCATE(query, QUERY_WORDS);
  ALLOCATE(key, KV_WORDS);
  ALLOCATE(value, KV_WORDS);
  ALLOCATE(mask, MASK_WORDS);
  ALLOCATE(attention, QUERY_WORDS);
#if KV_VARIANT == 1
  ALLOCATE(key_cache, CACHE_WORDS);
  ALLOCATE(value_cache, CACHE_WORDS);
  CHECK(clEnqueueFillBuffer(queue, key_cache, &poison, sizeof(poison), 0,
                            CACHE_WORDS * sizeof(poison), 0, 0, 0) == 0);
  CHECK(clEnqueueFillBuffer(queue, value_cache, &poison, sizeof(poison), 0,
                            CACHE_WORDS * sizeof(poison), 0, 0, 0) == 0);
#else
  ALLOCATE(past_key, CACHE_WORDS);
  ALLOCATE(past_value, CACHE_WORDS);
  ALLOCATE(present_key, CACHE_WORDS);
  ALLOCATE(present_value, CACHE_WORDS);
#endif

  udononnxSession_t *session = 0;
  CHECK(udononnxCreateSession(context, queue, "decoder", &session) == 0);
  CHECK(bind_fixed(session));
  for (int32_t index = FIRST_CASE; index < FIRST_CASE + RUNS; ++index) {
    CHECK(inputs[index * INPUT_WORDS] == KV_VARIANT);
    CHECK(run_record(session, index, KV_VARIANT == 1));
  }
#if KV_VARIANT == 0
  const int64_t invalid_past = inputs[4 * INPUT_WORDS + 1];
  CHECK(bind_caches(session, past_key, past_value, present_key, present_value,
                    invalid_past, invalid_past + 2, invalid_past, invalid_past,
                    invalid_past + 2));
  CHECK(udononnxRun(session) == UDONONNX_STATUS_INVALID_VALUE);
#elif KV_VARIANT == 1
  const int64_t conflict_past = inputs[(DENSE_CASES + 3) * INPUT_WORDS + 1];
  const int64_t conflict_pitch = inputs[(DENSE_CASES + 3) * INPUT_WORDS + 3];
  CHECK(bind_caches(session, key_cache, value_cache, key_cache, value_cache,
                    conflict_past, conflict_past + 1, conflict_pitch - 1,
                    conflict_pitch, conflict_pitch));
  CHECK(udononnxRun(session) == UDONONNX_STATUS_INVALID_VALUE);
#endif
  CHECK(udononnxReleaseSession(session) == 0);

#if KV_VARIANT == 1
  CHECK(clReleaseMemObject(value_cache) == 0);
  CHECK(clReleaseMemObject(key_cache) == 0);
#else
  CHECK(clReleaseMemObject(present_value) == 0);
  CHECK(clReleaseMemObject(present_key) == 0);
  CHECK(clReleaseMemObject(past_value) == 0);
  CHECK(clReleaseMemObject(past_key) == 0);
#endif
  CHECK(clReleaseMemObject(attention) == 0);
  CHECK(clReleaseMemObject(mask) == 0);
  CHECK(clReleaseMemObject(value) == 0);
  CHECK(clReleaseMemObject(key) == 0);
  CHECK(clReleaseMemObject(query) == 0);
  CHECK(clReleaseCommandQueue(queue) == 0);
  CHECK(clReleaseContext(context) == 0);
  return CL_SUCCESS;
}
