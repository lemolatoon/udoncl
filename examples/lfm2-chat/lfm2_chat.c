/* An LFM2.5-1.2B-JP chat for VRChat in one Host C file.
 *
 * U# calls the exports through the generated binding UdonclLfm2ChatBinding,
 * with the same exports and status semantics as
 * tests/infrastructure/fixtures/tinyllama-chat:
 *
 *   Initialize          create the OpenCL objects and the model session
 *   BeginMessage(text)  start tokenizing the next user message
 *   ContinueMessage()   tokenize a bounded slice; 1 while work is pending,
 *                       0 once the message is ready, -status on failure
 *   Generate            run the message, then reply greedily until
 *                       <|im_end|> or LFM2_MAX_NEW_TOKENS
 *   ReadStreamedText    copy the reply text that is final so far, also
 *                       while Generate runs
 *   ReadGeneratedTokens copy the token IDs of the last reply
 *   ReadConversationTokens
 *                       copy the committed history of the conversation
 *   RestoreConversation(tokens, count)
 *                       continue the conversation of another Host from its
 *                       committed history
 *   Dispose             release everything; Initialize may run again
 *
 * LFM2 has 16 layers: 10 short-convolution layers and 6 attention layers.
 * The model runs one position per udononnxRun: its past is a bounded
 * dimension of at most LFM2_CAPACITY - 1 rows (CMake's DIMENSION_BOUNDS),
 * bound at the extent the conversation reached. Each attention layer keeps
 * its K and V in one buffer of the whole capacity, bound both as the past
 * (t rows) and as the present (t + 1 rows), so a run writes only its own row
 * (in-place Concat). Each conv layer keeps its state, the last three
 * positions of its 2048 channels, in two buffers: the run reads the past and
 * writes the present, which the Host then copies into the past with
 * clEnqueueCopyBuffer. So every graph tensor keeps one binding, made once in
 * initialize, and the copy costs 24 KiB per conv layer and run.
 *
 * The conv state cannot be rewound: it holds no positions, only the effect
 * of every token so far. RestoreConversation therefore continues only a
 * history that extends the tokens the Host ran; any other history resets
 * the conv state to zero and replays from position 0.
 *
 * Every function stays within what udonclc lowers statically: each buffer
 * is created once in initialize, the loops that create, bind and release
 * the layers' buffers have a constant trip count, the conv state fills and
 * copies are written out per layer, and each graph tensor is bound from one
 * export. */
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdint.h>
#include <udoncl/array.h>
#include <udoncl/export.h>
#include <udoncl/string.h>
#include <udononnxruntime.h>
#include <udontokenizers.h>

#include <lfm2_tokenizer.h>

/* Unity imports the library under Assets/udoncl-generated/lfm2_chat. */
UDONCL_PROGRAM("lfm2_chat");

/* Both come from CMake (UDONCL_LFM2_CONTEXT_CAPACITY and
 * UDONCL_LFM2_MAX_NEW_TOKENS), which bounds the model's past with the same
 * capacity. */
#ifndef LFM2_CAPACITY
#define LFM2_CAPACITY 32768u
#endif
#ifndef LFM2_MAX_NEW_TOKENS
#define LFM2_MAX_NEW_TOKENS 32u
#endif

/* The logits are 65536 wide, but only the tokenizer's 64400 IDs are tokens:
 * the ArgMax never selects the rest and a restored history may not hold
 * them. */
#define TOKENS 64400u
#define LOGITS 65536u
#if LFM2_TOKENIZER_VOCAB_COUNT != 64400
#error "the LFM2 tokenizer is expected to have 64400 token IDs"
#endif
#define CONV_LAYERS 10
#define ATTENTION_LAYERS 6
/* udonclc unrolls only the loops that create, bind or release Device
 * buffers; the conv state fills and copies name each layer's buffers at a
 * constant index instead, X(0) to X(9). */
#define EACH_CONV_LAYER(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9)
/* One conv layer's state: [1, 2048, 3] floats. */
#define CONV_BYTES (2048u * 3u * sizeof(float))
/* One attention layer's K or V over the whole capacity: [1, 8, capacity,
 * 64] floats. */
#define CACHE_BYTES ((size_t)LFM2_CAPACITY * 8u * 64u * sizeof(float))
/* Tokenizer work per ContinueMessage call: about one UTF-16 code unit of
 * the message and chat template, or one step of merging. */
#define MESSAGE_WORK 32
/* The encoder holds the longest text it supports (32767 symbols, one per
 * UTF-8 byte), independent of the capacity. */
#define MESSAGE_WORDS LFM2_TOKENIZER_ENCODER_WORKSPACE_WORDS
#define REPLY_UNITS (LFM2_MAX_NEW_TOKENS * LFM2_TOKENIZER_MAX_PIECE_CODE_UNITS)

/* ArgMax is compiled ahead of time. The program source is a placeholder. */
#ifdef LFM2_TRITON_ARGMAX
static const char kernel_source[] = "argmax.py";
static const char argmax_name[] = "lfm2_argmax_triton";
#else
static const char kernel_source[] = "argmax.cl";
static const char argmax_name[] = "lfm2_argmax";
#endif

/* The graph tensors, named as in the ONNX model. Layers 2, 5, 8, 10, 12 and
 * 14 are attention layers, the others conv layers. */
#define ATTENTION_NAMES(prefix, suffix)                                        \
  {prefix "2" suffix,  prefix "5" suffix,  prefix "8" suffix,                  \
   prefix "10" suffix, prefix "12" suffix, prefix "14" suffix}
#define CONV_NAMES(prefix)                                                     \
  {prefix "0", prefix "1", prefix "3",  prefix "4",  prefix "6",               \
   prefix "7", prefix "9", prefix "11", prefix "13", prefix "15"}
static const char *const past_key_names[ATTENTION_LAYERS] =
    ATTENTION_NAMES("past_key_values.", ".key");
static const char *const past_value_names[ATTENTION_LAYERS] =
    ATTENTION_NAMES("past_key_values.", ".value");
static const char *const present_key_names[ATTENTION_LAYERS] =
    ATTENTION_NAMES("present.", ".key");
static const char *const present_value_names[ATTENTION_LAYERS] =
    ATTENTION_NAMES("present.", ".value");
static const char *const past_conv_names[CONV_LAYERS] =
    CONV_NAMES("past_conv.");
static const char *const present_conv_names[CONV_LAYERS] =
    CONV_NAMES("present_conv.");
static const int64_t token_dims[2] = {1, 1};
static const int64_t logits_dims[3] = {1, 1, LOGITS};
static const int64_t conv_dims[3] = {1, 2048, 3};
static const int64_t mask_buffer_dims[2] = {1, LFM2_CAPACITY};
static const int64_t cache_buffer_dims[4] = {1, 8, LFM2_CAPACITY, 64};
static const int64_t mask_one = 1;
static const float conv_zero = 0.0f;

/* OpenCL objects and the session, from initialize to dispose. */
static cl_context context;
static cl_command_queue queue;
static udononnxSession_t *session;
static cl_mem input_ids, position_ids, attention_mask, logits, token;
static cl_mem keys[ATTENTION_LAYERS], values[ATTENTION_LAYERS];
static cl_mem past_conv[CONV_LAYERS], present_conv[CONV_LAYERS];
static cl_program program;
static cl_kernel argmax;
static int initialized;

/* The conversation: the KV cache and the conv state hold the positions
 * [0, position), whose tokens are staged_tokens[0, position) below. The last
 * token of the previous reply was selected but never run; the next message
 * runs it first, followed by <|im_end|> when the reply was cut off. Those
 * closing tokens after the tokens that ran are the committed history: a
 * Host that ran exactly them continues the conversation the same way. */
static uint32_t position;
static int has_reply;
static uint32_t last_token;
/* Set when a generation failed; only Dispose + Initialize recover. */
static int failed;

/* The message being tokenized: the U# string of BeginMessage, the stage and
 * cursor of the chat template, and the encoder. Once ContinueMessage reports
 * 0 the message tokens are the first message_count words of the workspace. */
#define STAGE_IDLE 0
#define STAGE_FIRST 1
#define STAGE_TURN 2
#define STAGE_MERGE 3
static udon_string_t message;
static int32_t message_stage, message_cursor;
static udontokenizers_encoder_t encoder;
static int32_t message_words[MESSAGE_WORDS];
static uint32_t message_count;

/* The reply: its tokens and its text, decoded as the tokens arrive. */
static int32_t reply_tokens[LFM2_MAX_NEW_TOKENS];
static uint32_t reply_count;
static udontokenizers_decoder_t decoder;
static int32_t reply_units[REPLY_UNITS];
/* The token the ArgMax kernel selected, read back by the Host. */
static uint32_t selected;
/* Host sources of the non-blocking token and position uploads, indexed by
 * position, so a source stays intact until the queue has consumed it. */
static int64_t staged_tokens[LFM2_CAPACITY];
static int64_t staged_positions[LFM2_CAPACITY];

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

/* The tensors whose shape and buffer never change: the token, its
 * position, the logits of the one position a run computes, and each conv
 * layer's past and present state. */
static udononnxStatus_t bind_fixed(void) {
  udononnxStatus_t status;
  status = udononnxBindInput(session, "input_ids", input_ids, 2, token_dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxBindInput(session, "position_ids", position_ids, 2,
                             token_dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxBindOutput(session, "logits", logits, 3, logits_dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  for (int layer = 0; layer < CONV_LAYERS; ++layer) {
    status = udononnxBindInput(session, past_conv_names[layer],
                               past_conv[layer], 3, conv_dims, 0);
    if (status != UDONONNX_STATUS_SUCCESS)
      return status;
    status = udononnxBindOutput(session, present_conv_names[layer],
                                present_conv[layer], 3, conv_dims, 0);
    if (status != UDONONNX_STATUS_SUCCESS)
      return status;
  }
  return UDONONNX_STATUS_SUCCESS;
}

/* The state of position 0: every conv layer's past is zero. The KV cache
 * needs no reset, since a run at position t reads only rows below t. */
static udononnxStatus_t reset_conv_state(void) {
#define RESET_CONV(layer)                                                      \
  clEnqueueFillBuffer(queue, past_conv[layer], &conv_zero, sizeof(conv_zero),  \
                      0, CONV_BYTES, 0, 0, 0) != CL_SUCCESS ||
  if (EACH_CONV_LAYER(RESET_CONV) 0)
    return UDONONNX_STATUS_OPENCL_ERROR;
#undef RESET_CONV
  return UDONONNX_STATUS_SUCCESS;
}

/* The tensors of a run at position t: the mask of t + 1 ones, and each
 * attention layer's past of t rows and present of t + 1 rows, both the
 * leading block of the layer's buffer. */
static udononnxStatus_t bind_position(uint32_t t) {
  int64_t mask_dims[2] = {1, (int64_t)t + 1};
  int64_t past_dims[4] = {1, 8, (int64_t)t, 64};
  int64_t present_dims[4] = {1, 8, (int64_t)t + 1, 64};
  udononnxStatus_t status;
  status = udononnxBindInput(session, "attention_mask", attention_mask, 2,
                             mask_dims, mask_buffer_dims);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  for (int layer = 0; layer < ATTENTION_LAYERS; ++layer) {
    status = udononnxBindInput(session, past_key_names[layer], keys[layer], 4,
                               past_dims, cache_buffer_dims);
    if (status != UDONONNX_STATUS_SUCCESS)
      return status;
    status = udononnxBindInput(session, past_value_names[layer], values[layer],
                               4, past_dims, cache_buffer_dims);
    if (status != UDONONNX_STATUS_SUCCESS)
      return status;
    status = udononnxBindOutput(session, present_key_names[layer], keys[layer],
                                4, present_dims, cache_buffer_dims);
    if (status != UDONONNX_STATUS_SUCCESS)
      return status;
    status =
        udononnxBindOutput(session, present_value_names[layer], values[layer],
                           4, present_dims, cache_buffer_dims);
    if (status != UDONONNX_STATUS_SUCCESS)
      return status;
  }
  return UDONONNX_STATUS_SUCCESS;
}

/* Runs one token at the next position, then carries each conv layer's new
 * state into its past for the next run. */
static udononnxStatus_t run_token(uint32_t value) {
  udononnxStatus_t status;
  if (position >= LFM2_CAPACITY)
    return UDONONNX_STATUS_CAPACITY_EXCEEDED;
  staged_tokens[position] = value;
  staged_positions[position] = position;
  if (clEnqueueWriteBuffer(queue, input_ids, CL_FALSE, 0, sizeof(int64_t),
                           &staged_tokens[position], 0, 0, 0) != CL_SUCCESS ||
      clEnqueueWriteBuffer(queue, position_ids, CL_FALSE, 0, sizeof(int64_t),
                           &staged_positions[position], 0, 0, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  status = bind_position(position);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxRun(session);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
#define COPY_CONV(layer)                                                       \
  clEnqueueCopyBuffer(queue, present_conv[layer], past_conv[layer], 0, 0,      \
                      CONV_BYTES, 0, 0, 0) != CL_SUCCESS ||
  if (EACH_CONV_LAYER(COPY_CONV) 0)
    return UDONONNX_STATUS_OPENCL_ERROR;
#undef COPY_CONV
  ++position;
  return UDONONNX_STATUS_SUCCESS;
}

/* Greedy selection: the ArgMax kernel writes the index of the
 * largest logit among the token IDs into `token`, and the Host reads that
 * one word back. */
static udononnxStatus_t select_token(void) {
  size_t one = 1;
  if (clSetKernelArg(argmax, 0, sizeof(cl_mem), &logits) != CL_SUCCESS ||
      clSetKernelArg(argmax, 1, sizeof(cl_mem), &token) != CL_SUCCESS ||
      clEnqueueNDRangeKernel(queue, argmax, 1, 0, &one, &one, 0, 0, 0) !=
          CL_SUCCESS ||
      clEnqueueReadBuffer(queue, token, CL_TRUE, 0, sizeof(selected), &selected,
                          0, 0, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  return selected < TOKENS ? UDONONNX_STATUS_SUCCESS
                           : UDONONNX_STATUS_EXECUTION_FAILURE;
}

UDONCL_EXPORT udononnxStatus_t initialize(void) {
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  const char *source = kernel_source;
  cl_int error = CL_SUCCESS;
  udontokenizers_model_t model;
  udononnxStatus_t status;
  if (initialized)
    return UDONONNX_STATUS_INVALID_STATE;
  if (clGetPlatformIDs(1, &platform, 0) != CL_SUCCESS ||
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  context = clCreateContext(0, 1, &device, 0, 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  queue = clCreateCommandQueue(context, device, 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  input_ids =
      clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(int64_t), 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  position_ids =
      clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(int64_t), 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  attention_mask = clCreateBuffer(context, CL_MEM_READ_WRITE,
                                  LFM2_CAPACITY * sizeof(int64_t), 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  logits = clCreateBuffer(context, CL_MEM_READ_WRITE, LOGITS * sizeof(float), 0,
                          &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  token =
      clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(uint32_t), 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  for (int layer = 0; layer < ATTENTION_LAYERS; ++layer) {
    keys[layer] =
        clCreateBuffer(context, CL_MEM_READ_WRITE, CACHE_BYTES, 0, &error);
    if (error != CL_SUCCESS)
      return UDONONNX_STATUS_OPENCL_ERROR;
    values[layer] =
        clCreateBuffer(context, CL_MEM_READ_WRITE, CACHE_BYTES, 0, &error);
    if (error != CL_SUCCESS)
      return UDONONNX_STATUS_OPENCL_ERROR;
  }
  for (int layer = 0; layer < CONV_LAYERS; ++layer) {
    past_conv[layer] =
        clCreateBuffer(context, CL_MEM_READ_WRITE, CONV_BYTES, 0, &error);
    if (error != CL_SUCCESS)
      return UDONONNX_STATUS_OPENCL_ERROR;
    present_conv[layer] =
        clCreateBuffer(context, CL_MEM_READ_WRITE, CONV_BYTES, 0, &error);
    if (error != CL_SUCCESS)
      return UDONONNX_STATUS_OPENCL_ERROR;
  }
  status = udononnxCreateSession(context, queue, "lfm2", &session);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = bind_fixed();
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  /* Every leading block of the mask is all ones. */
  if (clEnqueueFillBuffer(queue, attention_mask, &mask_one, sizeof(mask_one), 0,
                          LFM2_CAPACITY * sizeof(int64_t), 0, 0,
                          0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  status = reset_conv_state();
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  program = clCreateProgramWithSource(context, 1, &source, 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  if (clBuildProgram(program, 0, 0, 0, 0, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  argmax = clCreateKernel(program, argmax_name, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  /* A new conversation with no reply yet. */
  lfm2_tokenizerInitializeModel(&model);
  status = tokenizer_status(udontokenizersDecoderBeginRaw(
      &model, &decoder, reply_units, REPLY_UNITS, 1));
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  position = 0;
  has_reply = 0;
  failed = 0;
  message_stage = STAGE_IDLE;
  message_count = 0;
  reply_count = 0;
  initialized = 1;
  return UDONONNX_STATUS_SUCCESS;
}

/* Starts tokenizing `text` as the next user message: the first message of
 * a conversation is BOS + the chat template's user turn + the generation
 * prompt, with no system prompt; a later one continues after the previous
 * reply. A message that is ready but was not generated yet is replaced. */
UDONCL_EXPORT udononnxStatus_t begin_message(udon_string_t text) {
  udontokenizers_model_t model;
  udononnxStatus_t status;
  int first;
  if (!initialized)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  if (failed)
    return UDONONNX_STATUS_INVALID_STATE;
  message_stage = STAGE_IDLE;
  message_count = 0;
  lfm2_tokenizerInitializeModel(&model);
  /* Only the first message starts with BOS, which the encoder adds: the
   * chat template's literals leave it out. After a restore the reply is
   * already in the KV cache and the conv state. */
  first = !has_reply && position == 0;
  status = tokenizer_status(udontokenizersEncoderBeginRaw(
      &model, &encoder, message_words, MESSAGE_WORDS, first));
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  message = text;
  message_cursor = 0;
  message_stage = first ? STAGE_FIRST : STAGE_TURN;
  return UDONONNX_STATUS_SUCCESS;
}

/* Does at most MESSAGE_WORK units of tokenizer work on the begun message.
 * Returns 1 while work is pending, 0 once the message is ready for Generate
 * and -status on failure, which abandons the message. A message that does
 * not fit the rest of the capacity fails with CAPACITY_EXCEEDED. */
UDONCL_EXPORT int32_t continue_message(void) {
  udontokenizers_model_t model;
  udontokenizers_chat_template_t chat;
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  int32_t remaining = MESSAGE_WORK;
  int32_t finished = 0;
  uint32_t closing;
  if (!initialized)
    return -(int32_t)UDONONNX_STATUS_NOT_INITIALIZED;
  if (message_stage == STAGE_IDLE)
    return -(int32_t)UDONONNX_STATUS_INVALID_STATE;
  lfm2_tokenizerInitializeModel(&model);
  lfm2_tokenizerInitializeChatTemplate(&chat);
  /* The chat template around the message, then the generation prompt. */
  while (remaining > 0 && message_stage != STAGE_MERGE) {
    int32_t before = message_cursor;
    if (message_stage == STAGE_FIRST)
      status = udontokenizersEncoderAppendChatMessagePartRaw(
          &model, &chat, &encoder, UDONTOKENIZERS_CHAT_ROLE_USER, message,
          &message_cursor, remaining, &finished, message_words);
    else
      status = udontokenizersEncoderAppendChatTurnPartRaw(
          &model, &chat, &encoder, UDONTOKENIZERS_CHAT_ROLE_ASSISTANT,
          UDONTOKENIZERS_CHAT_ROLE_USER, message, &message_cursor, remaining,
          &finished, message_words);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      break;
    remaining -= message_cursor - before;
    if (finished) {
      status = udontokenizersEncoderAppendChatGenerationPromptRaw(
          &model, &chat, &encoder, message_words);
      message_stage = STAGE_MERGE;
      if (status != UDONTOKENIZERS_STATUS_SUCCESS)
        break;
    }
  }
  /* Merging the symbols into tokens. */
  finished = 0;
  if (status == UDONTOKENIZERS_STATUS_SUCCESS && remaining > 0)
    status = udontokenizersEncoderStepRaw(&model, &encoder, message_words,
                                          remaining, &finished);
  if (status != UDONTOKENIZERS_STATUS_SUCCESS) {
    message_stage = STAGE_IDLE;
    return -(int32_t)tokenizer_status(status);
  }
  if (!finished)
    return 1;
  message_stage = STAGE_IDLE;
  /* The tokens that close the previous reply run before the message, and
   * every run position stays below the capacity. */
  closing =
      has_reply ? (last_token == (uint32_t)model.eos_token_id ? 1u : 2u) : 0u;
  if (encoder.count <= 0 || closing > LFM2_CAPACITY - position ||
      (uint32_t)encoder.count > LFM2_CAPACITY - position - closing)
    return -(int32_t)UDONONNX_STATUS_CAPACITY_EXCEEDED;
  message_count = (uint32_t)encoder.count;
  return 0;
}

/* A generation that failed leaves the conversation unusable. */
static udononnxStatus_t fail(udononnxStatus_t status) {
  failed = 1;
  return status;
}

/* Runs the ready message, one token per run, then replies: the ArgMax of
 * each run's logits is the next token, which runs in turn until
 * <|im_end|> or the reply limit. The limit is LFM2_MAX_NEW_TOKENS or what
 * the capacity still holds. The last token is left for the next message to
 * run. */
UDONCL_EXPORT udononnxStatus_t generate(void) {
  udontokenizers_model_t model;
  udononnxStatus_t status;
  uint32_t count = message_count, index, limit;
  int32_t length = 0;
  if (!initialized)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  if (failed || !count || count > LFM2_CAPACITY)
    return UDONONNX_STATUS_INVALID_STATE;
  message_count = 0;
  reply_count = 0;
  lfm2_tokenizerInitializeModel(&model);
  status = tokenizer_status(udontokenizersDecoderBeginRaw(
      &model, &decoder, reply_units, REPLY_UNITS, 1));
  if (status != UDONONNX_STATUS_SUCCESS)
    return fail(status);
  /* Close the previous reply: its last token, and <|im_end|> when it was
   * cut off. */
  if (has_reply) {
    has_reply = 0;
    status = run_token(last_token);
    if (status != UDONONNX_STATUS_SUCCESS)
      return fail(status);
    if (last_token != (uint32_t)model.eos_token_id) {
      status = run_token((uint32_t)model.eos_token_id);
      if (status != UDONONNX_STATUS_SUCCESS)
        return fail(status);
    }
  }
  for (index = 0; index < count; ++index) {
    status = run_token((uint32_t)message_words[index]);
    if (status != UDONONNX_STATUS_SUCCESS)
      return fail(status);
  }
  limit = LFM2_CAPACITY + 1u - position;
  if (limit > LFM2_MAX_NEW_TOKENS)
    limit = LFM2_MAX_NEW_TOKENS;
  for (index = 0; index < limit; ++index) {
    /* The token selected last runs before the next one is selected. */
    if (index > 0) {
      status = run_token(selected);
      if (status != UDONONNX_STATUS_SUCCESS)
        return fail(status);
    }
    status = select_token();
    if (status != UDONONNX_STATUS_SUCCESS)
      return fail(status);
    reply_tokens[index] = (int32_t)selected;
    reply_count = index + 1u;
    status = tokenizer_status(udontokenizersDecoderAppendRaw(
        &model, &decoder, (int32_t)selected, reply_units));
    if (status != UDONONNX_STATUS_SUCCESS)
      return fail(status);
    if (selected == (uint32_t)model.eos_token_id)
      break;
  }
  status = tokenizer_status(
      udontokenizersDecoderFinishRaw(&model, &decoder, reply_units, &length));
  if (status != UDONONNX_STATUS_SUCCESS)
    return fail(status);
  last_token = selected;
  has_reply = 1;
  return UDONONNX_STATUS_SUCCESS;
}

/* Copies the final UTF-16 code units of the reply from `offset` on to the
 * start of `destination`, at most its length. Returns the number copied or
 * -status. The text only grows while Generate runs and is the whole reply
 * once it completed; special tokens such as <|im_end|> are skipped, and the
 * bytes of a character split over several tokens wait for its last one. */
UDONCL_EXPORT_WHILE_BUSY int32_t
read_streamed_text(udon_int32_array_t destination, uint32_t offset) {
  int32_t count, index;
  if (!initialized)
    return -(int32_t)UDONONNX_STATUS_NOT_INITIALIZED;
  if (offset > (uint32_t)decoder.final_count)
    return -(int32_t)UDONONNX_STATUS_INVALID_VALUE;
  count = decoder.final_count - (int32_t)offset;
  if (count > udonInt32ArrayLength(destination))
    count = udonInt32ArrayLength(destination);
  for (index = 0; index < count; ++index)
    udonInt32ArraySet(destination, index, reply_units[(int32_t)offset + index]);
  return count;
}

/* Copies the token IDs of the last reply to `destination`. Returns their
 * number or -status. */
UDONCL_EXPORT int32_t read_generated_tokens(udon_int32_array_t destination) {
  uint32_t count = reply_count, index;
  if (!initialized)
    return -(int32_t)UDONONNX_STATUS_NOT_INITIALIZED;
  if (count > LFM2_MAX_NEW_TOKENS)
    return -(int32_t)UDONONNX_STATUS_EXECUTION_FAILURE;
  if (udonInt32ArrayLength(destination) < (int32_t)count)
    return -(int32_t)UDONONNX_STATUS_INVALID_VALUE;
  for (index = 0; index < count; ++index)
    udonInt32ArraySet(destination, (int32_t)index, reply_tokens[index]);
  return (int32_t)count;
}

/* Copies the committed history of the conversation to `destination`: the
 * tokens that ran, then the tokens that close the last reply (its last
 * token, and <|im_end|> when it was cut off). RestoreConversation continues
 * the conversation from it on another Host. Returns the number of tokens or
 * -status; a history beyond the capacity, which no message could follow,
 * fails with CAPACITY_EXCEEDED. */
UDONCL_EXPORT int32_t read_conversation_tokens(udon_int32_array_t destination) {
  udontokenizers_model_t model;
  uint32_t count = position, closing = 0, index;
  if (!initialized)
    return -(int32_t)UDONONNX_STATUS_NOT_INITIALIZED;
  if (failed)
    return -(int32_t)UDONONNX_STATUS_INVALID_STATE;
  if (count > LFM2_CAPACITY)
    return -(int32_t)UDONONNX_STATUS_EXECUTION_FAILURE;
  lfm2_tokenizerInitializeModel(&model);
  if (has_reply)
    closing = last_token == (uint32_t)model.eos_token_id ? 1u : 2u;
  if (closing > LFM2_CAPACITY - count)
    return -(int32_t)UDONONNX_STATUS_CAPACITY_EXCEEDED;
  if (udonInt32ArrayLength(destination) < (int32_t)(count + closing))
    return -(int32_t)UDONONNX_STATUS_INVALID_VALUE;
  for (index = 0; index < count; ++index)
    udonInt32ArraySet(destination, (int32_t)index,
                      (int32_t)staged_tokens[index]);
  if (closing > 0)
    udonInt32ArraySet(destination, (int32_t)count, (int32_t)last_token);
  if (closing > 1)
    udonInt32ArraySet(destination, (int32_t)count + 1, model.eos_token_id);
  return (int32_t)count + (int32_t)closing;
}

/* Replaces the conversation with the committed history tokens[0, count)
 * that ReadConversationTokens copied, usually on another Host. A history
 * that starts with every token the Host ran continues from there: only the
 * rest runs, one token per run. The conv state cannot be rewound, so any
 * other history (a shorter one, or one that differs) resets it and runs
 * from position 0. Count 0 starts a new conversation. A history beyond the
 * capacity fails with CAPACITY_EXCEEDED and a token outside the 64400 token
 * IDs with INVALID_VALUE, both leaving the conversation unchanged.
 * Otherwise a message that was not generated yet and the last reply's text
 * and tokens are dropped. */
UDONCL_EXPORT udononnxStatus_t restore_conversation(udon_int32_array_t tokens,
                                                    int32_t count) {
  udontokenizers_model_t model;
  udononnxStatus_t status;
  uint32_t total, index;
  int extends;
  if (!initialized)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  if (failed)
    return UDONONNX_STATUS_INVALID_STATE;
  if (count < 0)
    return UDONONNX_STATUS_INVALID_VALUE;
  if ((uint32_t)count > LFM2_CAPACITY)
    return UDONONNX_STATUS_CAPACITY_EXCEEDED;
  if (count > udonInt32ArrayLength(tokens))
    return UDONONNX_STATUS_INVALID_VALUE;
  total = (uint32_t)count;
  for (index = 0; index < total; ++index) {
    int32_t value = udonInt32ArrayGet(tokens, (int32_t)index);
    if (value < 0 || value >= (int32_t)TOKENS)
      return UDONONNX_STATUS_INVALID_VALUE;
  }
  /* Whether the history extends the tokens that ran. */
  extends = position <= total;
  for (index = 0; extends && index < position; ++index)
    if (staged_tokens[index] != udonInt32ArrayGet(tokens, (int32_t)index))
      extends = 0;
  lfm2_tokenizerInitializeModel(&model);
  status = tokenizer_status(udontokenizersDecoderBeginRaw(
      &model, &decoder, reply_units, REPLY_UNITS, 1));
  if (status != UDONONNX_STATUS_SUCCESS)
    return fail(status);
  message_stage = STAGE_IDLE;
  message_count = 0;
  reply_count = 0;
  has_reply = 0;
  if (!extends) {
    position = 0;
    status = reset_conv_state();
    if (status != UDONONNX_STATUS_SUCCESS)
      return fail(status);
  }
  /* A run may suspend the export until a later frame: the rest of the
   * history is staged first, so `tokens` is only read before the first run. */
  for (index = position; index < total; ++index)
    staged_tokens[index] = udonInt32ArrayGet(tokens, (int32_t)index);
  for (index = position; index < total; ++index) {
    status = run_token((uint32_t)staged_tokens[index]);
    if (status != UDONONNX_STATUS_SUCCESS)
      return fail(status);
  }
  return UDONONNX_STATUS_SUCCESS;
}

/* Releases everything initialize created. Initialize may run again, which
 * starts a new conversation. */
UDONCL_EXPORT udononnxStatus_t dispose(void) {
  udononnxStatus_t status;
  if (!initialized)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  status = udononnxReleaseSession(session);
  clReleaseKernel(argmax);
  clReleaseProgram(program);
  for (int layer = 0; layer < CONV_LAYERS; ++layer) {
    clReleaseMemObject(past_conv[layer]);
    clReleaseMemObject(present_conv[layer]);
  }
  for (int layer = 0; layer < ATTENTION_LAYERS; ++layer) {
    clReleaseMemObject(keys[layer]);
    clReleaseMemObject(values[layer]);
  }
  clReleaseMemObject(token);
  clReleaseMemObject(logits);
  clReleaseMemObject(attention_mask);
  clReleaseMemObject(position_ids);
  clReleaseMemObject(input_ids);
  clReleaseCommandQueue(queue);
  clReleaseContext(context);
  message_stage = STAGE_IDLE;
  message_count = 0;
  initialized = 0;
  return status;
}
