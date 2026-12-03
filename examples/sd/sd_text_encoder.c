#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdint.h>
#include <udoncl/array.h>
#include <udoncl/export.h>
#include <udoncl/string.h>
#include <udononnxruntime.h>
#include <udontokenizers.h>

#include <clip_tokenizer.h>

#include "sd_prompt.h"

/* Unity imports the library under Assets/udoncl-generated/sd_text_encoder
 * and names its U# binding UdonclSdTextEncoderBinding. */
UDONCL_PROGRAM("sd_text_encoder");

/* The text conditioning of SD 1.5 for classifier-free guidance: row 0 is
 * the empty prompt, row 1 the example's fixed prompt (sd_prompt.h). The
 * Host tokenizes both with the CLIP tokenizer as diffusers does (BOS, the
 * text, EOS, truncated and padded to 77 tokens), writes their token IDs to
 * `input_ids` (int64 [2, 77]), and the text encoder writes
 * `hidden_states` (last_hidden_state, [2, 77, 768]). */
UDONCL_PUBLIC(long) cl_mem input_ids;
UDONCL_PUBLIC(float) cl_mem hidden_states;

#define BATCH 2
#define TOKENS CLIP_TOKENIZER_MODEL_MAX_LENGTH
#define WIDTH 768
/* Tokenizer work per Tokenize call: about one UTF-16 code unit of a prompt,
 * or one step of merging. */
#define TOKENIZE_WORK 64
/* The encoder holds the longest text the tokenizer supports. */
#define ENCODER_WORDS CLIP_TOKENIZER_ENCODER_WORKSPACE_WORDS

static const int64_t input_ids_dims[2] = {BATCH, TOKENS};
static const int64_t hidden_states_dims[3] = {BATCH, TOKENS, WIDTH};
static const uint16_t no_units[1] = {0};

static cl_context udoncl_context;
static cl_command_queue queue;
static udononnxSession_t *session;

/* The prompts of the batch, the row being tokenized and its cursor, and the
 * token IDs: int64 for the non-blocking upload of Run, which a later
 * Tokenize does not overwrite (only initialize starts it again). */
static udon_string_t empty_prompt;
static udon_string_t prompt;
static int32_t row = BATCH;
static int32_t cursor;
static int32_t appended;
static int32_t encoder_words[ENCODER_WORDS];
static udontokenizers_encoder_t encoder;
static int64_t token_ids[BATCH * TOKENS];
static int32_t tokenized;

static udononnxStatus_t tokenizer_status(udontokenizersStatus_t status) {
  switch (status) {
  case UDONTOKENIZERS_STATUS_SUCCESS:
    return UDONONNX_STATUS_SUCCESS;
  case UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL:
    return UDONONNX_STATUS_CAPACITY_EXCEEDED;
  case UDONTOKENIZERS_STATUS_INVALID_UTF16:
  case UDONTOKENIZERS_STATUS_INVALID_ARGUMENT:
    return UDONONNX_STATUS_INVALID_VALUE;
  default:
    return UDONONNX_STATUS_EXECUTION_FAILURE;
  }
}

static int release(cl_mem *memory) {
  int failed = *memory && clReleaseMemObject(*memory) != CL_SUCCESS;
  *memory = 0;
  return failed;
}

static udononnxStatus_t release_resources(void) {
  int failed = 0;
  udononnxStatus_t status = UDONONNX_STATUS_SUCCESS;
  if (session) {
    status = udononnxReleaseSession(session);
    session = 0;
  }
  failed |= release(&hidden_states);
  failed |= release(&input_ids);
  if (queue) {
    failed |= clReleaseCommandQueue(queue) != CL_SUCCESS;
    queue = 0;
  }
  if (udoncl_context) {
    failed |= clReleaseContext(udoncl_context) != CL_SUCCESS;
    udoncl_context = 0;
  }
  row = BATCH;
  tokenized = 0;
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  return failed ? UDONONNX_STATUS_OPENCL_ERROR : UDONONNX_STATUS_SUCCESS;
}

static udontokenizersStatus_t begin_row(const udontokenizers_model_t *model) {
  cursor = 0;
  appended = 0;
  return udontokenizersEncoderBeginRaw(model, &encoder, encoder_words,
                                       ENCODER_WORDS, 1);
}

/* Creates the session and binds the token IDs and the hidden states. The
 * prompts are tokenized by Tokenize. */
UDONCL_EXPORT udononnxStatus_t initialize(void) {
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  cl_int error = CL_SUCCESS;
  udontokenizers_model_t model;
  udononnxStatus_t status = UDONONNX_STATUS_OPENCL_ERROR;
  if (session)
    return UDONONNX_STATUS_BUSY;
  if (clGetPlatformIDs(1, &platform, 0) != CL_SUCCESS ||
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  udoncl_context = clCreateContext(0, 1, &device, 0, 0, &error);
  if (!udoncl_context || error != CL_SUCCESS)
    goto fail;
  queue = clCreateCommandQueue(udoncl_context, device, 0, &error);
  if (!queue || error != CL_SUCCESS)
    goto fail;
  input_ids = clCreateBuffer(udoncl_context, CL_MEM_READ_ONLY,
                             sizeof(token_ids), 0, &error);
  if (!input_ids || error != CL_SUCCESS)
    goto fail;
  hidden_states =
      clCreateBuffer(udoncl_context, CL_MEM_WRITE_ONLY,
                     (size_t)BATCH * TOKENS * WIDTH * sizeof(float), 0, &error);
  if (!hidden_states || error != CL_SUCCESS)
    goto fail;
  status =
      udononnxCreateSession(udoncl_context, queue, "text_encoder", &session);
  if (status != UDONONNX_STATUS_SUCCESS)
    goto fail;
  status =
      udononnxBindInput(session, "input_ids", input_ids, 2, input_ids_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = udononnxBindOutput(session, "last_hidden_state", hidden_states, 3,
                                hidden_states_dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    goto fail;
  empty_prompt = udonStringFromUtf16(no_units, 0);
  prompt = udonStringFromUtf16(sd_prompt_units, SD_PROMPT_LENGTH);
  clip_tokenizerInitializeModel(&model);
  row = 0;
  tokenized = 0;
  status = tokenizer_status(begin_row(&model));
  if (status != UDONONNX_STATUS_SUCCESS)
    goto fail;
  return UDONONNX_STATUS_SUCCESS;
fail:
  release_resources();
  return status;
}

/* Does at most TOKENIZE_WORK units of tokenizer work on the prompts, on the
 * Host only. Returns 1 while work is pending, 0 once the token IDs of both
 * rows are ready, and -status on failure. */
UDONCL_EXPORT int32_t tokenize(void) {
  udontokenizers_model_t model;
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  int32_t remaining = TOKENIZE_WORK;
  int32_t finished = 0;
  int32_t count = 0;
  int32_t index;
  if (!session)
    return -(int32_t)UDONONNX_STATUS_NOT_INITIALIZED;
  if (tokenized)
    return 0;
  if (row >= BATCH)
    return -(int32_t)UDONONNX_STATUS_INVALID_STATE;
  clip_tokenizerInitializeModel(&model);
  while (remaining > 0 && row < BATCH) {
    if (!appended) {
      int32_t before = cursor;
      finished = 0;
      /* The first row is the empty prompt of classifier-free guidance. */
      if (row)
        status = udontokenizersEncoderAppendPartRaw(&model, &encoder, prompt,
                                                    &cursor, remaining,
                                                    &finished, encoder_words);
      else
        status = udontokenizersEncoderAppendPartRaw(
            &model, &encoder, empty_prompt, &cursor, remaining, &finished,
            encoder_words);
      if (status != UDONTOKENIZERS_STATUS_SUCCESS)
        break;
      remaining -= cursor - before;
      if (cursor == before)
        --remaining;
      appended = finished;
      continue;
    }
    finished = 0;
    status = udontokenizersEncoderStepRaw(&model, &encoder, encoder_words,
                                          remaining, &finished);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      break;
    remaining = 0;
    if (!finished)
      break;
    status = udontokenizersEncoderFinishPaddedRaw(
        &model, &encoder, encoder_words, TOKENS, CLIP_TOKENIZER_PAD_TOKEN_ID,
        &count);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      break;
    for (index = 0; index < TOKENS; ++index)
      token_ids[row * TOKENS + index] = encoder_words[index];
    ++row;
    if (row < BATCH) {
      status = begin_row(&model);
      if (status != UDONTOKENIZERS_STATUS_SUCCESS)
        break;
    }
  }
  if (status != UDONTOKENIZERS_STATUS_SUCCESS) {
    row = BATCH;
    return -(int32_t)tokenizer_status(status);
  }
  if (row < BATCH)
    return 1;
  tokenized = 1;
  return 0;
}

/* Uploads the token IDs to input_ids and encodes them. It returns once the
 * run is enqueued: StartReadHiddenStates reads through the same in-order
 * queue. */
UDONCL_EXPORT udononnxStatus_t run(void) {
  if (!session)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  if (!tokenized)
    return UDONONNX_STATUS_INVALID_STATE;
  if (clEnqueueWriteBuffer(queue, input_ids, CL_FALSE, 0, sizeof(token_ids),
                           token_ids, 0, 0, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  return udononnxRun(session);
}

/* Copies the token IDs of both rows (row-major, 2 x 77) to `destination`.
 * Returns their number or -status. */
UDONCL_EXPORT int32_t read_token_ids(udon_int32_array_t destination) {
  int32_t index;
  if (!session)
    return -(int32_t)UDONONNX_STATUS_NOT_INITIALIZED;
  if (!tokenized)
    return -(int32_t)UDONONNX_STATUS_INVALID_STATE;
  if (udonInt32ArrayLength(destination) < BATCH * TOKENS)
    return -(int32_t)UDONONNX_STATUS_INVALID_VALUE;
  for (index = 0; index < BATCH * TOKENS; ++index)
    udonInt32ArraySet(destination, index, (int32_t)token_ids[index]);
  return BATCH * TOKENS;
}

/* Releases the session and the buffers; initialize may run again. */
UDONCL_EXPORT udononnxStatus_t dispose(void) {
  if (!session)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  return release_resources();
}
