/* Native test of examples/lfm2-chat/lfm2_chat.c.
 *
 * The Host runs against a fake OpenCL implementation and a fake UdonONNX
 * session defined here. The session keeps the binding of every graph input
 * and output, as the real one does, and every run checks that the Host bound
 * one position t: the token and its position (1 x 1), the attention mask of
 * t + 1 ones in its buffer of the capacity, each attention layer's past of t
 * rows and present of t + 1 rows in one buffer of the capacity, and each
 * conv layer's past and present state in two buffers of their own.
 *
 * The fake model writes a new present conv state on every run. A run at
 * position 0 requires every past conv state to be zero; any other run must
 * follow the previous run's position and see exactly the conv state that run
 * wrote, copied into the past by the Host. So the conv state of a run is that
 * of the tokens before it, which the Host can only rebuild from position 0.
 *
 * The fake logits make the token of a test script the largest of the 64400
 * token IDs, with larger logits at 64400 and above, and the ArgMax launch
 * runs the real kernel of argmax.cl, compiled as C here. A second Host
 * session restores the committed history of the first (the conversation
 * sync of the example). tests/boundary/lfm2_chat_host.py generates the
 * expectations (lfm2_chat_expected.h) from the pinned tokenizer with Hugging
 * Face `tokenizers`, compiles this file with the Host, the tokenizer tables
 * and UdonTokenizers, and runs it. */
#include <CL/cl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <udoncl/array.h>
#include <udoncl/onnx_types.h>
#include <udoncl/string.h>
#include <udononnxruntime.h>

#include "lfm2_chat_expected.h"

#define EXPECT(x)                                                              \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "line %d: %s\n", __LINE__, #x);                          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define CONV_LAYERS 10
#define ATTENTION_LAYERS 6
#define TOKENS 64400
#define LOGITS 65536
#define CONV_FLOATS (2048 * 3)
#define EOS 7

static const int conv_layers[CONV_LAYERS] = {0, 1, 3, 4, 6, 7, 9, 11, 13, 15};
static const int attention_layers[ATTENTION_LAYERS] = {2, 5, 8, 10, 12, 14};

udononnxStatus_t initialize(void);
udononnxStatus_t begin_message(udon_string_t text);
int32_t continue_message(void);
udononnxStatus_t generate(void);
int32_t read_streamed_text(udon_int32_array_t destination, uint32_t offset);
int32_t read_generated_tokens(udon_int32_array_t destination);
int32_t read_conversation_tokens(udon_int32_array_t destination);
udononnxStatus_t restore_conversation(udon_int32_array_t tokens, int32_t count);
udononnxStatus_t dispose(void);

/* The ArgMax kernel of the example, as C. */
#define __kernel static
#define __global
typedef unsigned int uint;
static size_t get_global_id(unsigned dimension) {
  (void)dimension;
  return 0;
}
#include "argmax.cl"

/* ------------------------------------------------------------------------ */
/* Fake OpenCL: every object counts as live until released. Commands run    */
/* when they are enqueued. A new buffer holds garbage, not zeros.           */

struct _cl_platform_id {
  int unused;
};
struct _cl_device_id {
  int unused;
};
struct _cl_context {
  int live;
};
struct _cl_command_queue {
  int live;
};
struct _cl_mem {
  int live;
  size_t size;
  cl_mem_flags flags;
  unsigned char *data;
};
struct _cl_program {
  int live, built;
};
struct _cl_kernel {
  int live;
  cl_mem args[2];
  int set[2];
};

static struct _cl_platform_id platform;
static struct _cl_device_id device;
static int live_objects, created_buffers;
static struct _cl_command_queue *the_queue;
/* Conv state transfers: present -> past copies and zero fills of a past. */
static int conv_copies, conv_resets;

CL_API_ENTRY cl_int CL_API_CALL clGetPlatformIDs(cl_uint count,
                                                 cl_platform_id *platforms,
                                                 cl_uint *available) {
  if (count && platforms)
    platforms[0] = &platform;
  if (available)
    *available = 1;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clGetDeviceIDs(cl_platform_id p,
                                               cl_device_type type,
                                               cl_uint count,
                                               cl_device_id *devices,
                                               cl_uint *available) {
  if (p != &platform || type != CL_DEVICE_TYPE_GPU)
    return CL_INVALID_VALUE;
  if (count && devices)
    devices[0] = &device;
  if (available)
    *available = 1;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_context CL_API_CALL clCreateContext(
    const cl_context_properties *properties, cl_uint count,
    const cl_device_id *devices,
    void(CL_CALLBACK *notify)(const char *, const void *, size_t, void *),
    void *user, cl_int *error) {
  struct _cl_context *context = calloc(1, sizeof(*context));
  (void)properties;
  (void)notify;
  (void)user;
  EXPECT(count == 1 && devices[0] == &device);
  context->live = 1;
  ++live_objects;
  *error = CL_SUCCESS;
  return context;
}

CL_API_ENTRY cl_command_queue CL_API_CALL
clCreateCommandQueue(cl_context context, cl_device_id d,
                     cl_command_queue_properties properties, cl_int *error) {
  struct _cl_command_queue *queue = calloc(1, sizeof(*queue));
  EXPECT(context->live && d == &device && !properties);
  queue->live = 1;
  ++live_objects;
  the_queue = queue;
  *error = CL_SUCCESS;
  return queue;
}

CL_API_ENTRY cl_mem CL_API_CALL clCreateBuffer(cl_context context,
                                               cl_mem_flags flags, size_t size,
                                               void *host, cl_int *error) {
  struct _cl_mem *memory = calloc(1, sizeof(*memory));
  EXPECT(context->live && !host && size);
  memory->live = 1;
  memory->size = size;
  memory->flags = flags;
  memory->data = malloc(size);
  EXPECT(memory->data);
  memset(memory->data, 0xA5, size);
  ++live_objects;
  ++created_buffers;
  *error = CL_SUCCESS;
  return memory;
}

static void check_transfer(cl_command_queue queue, cl_mem memory, size_t offset,
                           size_t size, const void *pointer, cl_uint waits) {
  EXPECT(queue == the_queue && queue->live && memory && memory->live);
  EXPECT(pointer && size && offset + size <= memory->size && !waits);
}

CL_API_ENTRY cl_int CL_API_CALL
clEnqueueWriteBuffer(cl_command_queue queue, cl_mem memory, cl_bool blocking,
                     size_t offset, size_t size, const void *source,
                     cl_uint waits, const cl_event *list, cl_event *event) {
  (void)blocking;
  (void)list;
  check_transfer(queue, memory, offset, size, source, waits);
  EXPECT(!event);
  memcpy(memory->data + offset, source, size);
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL
clEnqueueReadBuffer(cl_command_queue queue, cl_mem memory, cl_bool blocking,
                    size_t offset, size_t size, void *destination,
                    cl_uint waits, const cl_event *list, cl_event *event) {
  (void)list;
  check_transfer(queue, memory, offset, size, destination, waits);
  /* The Host reads only the selected token, and waits for it. */
  EXPECT(blocking == CL_TRUE && !event && size == 4);
  memcpy(destination, memory->data + offset, size);
  return CL_SUCCESS;
}

static int conv_layer_of(cl_mem memory, int present);

CL_API_ENTRY cl_int CL_API_CALL
clEnqueueFillBuffer(cl_command_queue queue, cl_mem memory, const void *pattern,
                    size_t pattern_size, size_t offset, size_t size,
                    cl_uint waits, const cl_event *list, cl_event *event) {
  size_t at;
  (void)list;
  check_transfer(queue, memory, offset, size, pattern, waits);
  EXPECT(!event && pattern_size && size % pattern_size == 0);
  for (at = offset; at < offset + size; at += pattern_size)
    memcpy(memory->data + at, pattern, pattern_size);
  /* A conv state is only ever reset as a whole, to zero. */
  if (conv_layer_of(memory, 0) >= 0) {
    EXPECT(offset == 0 && size == memory->size);
    for (at = 0; at < size; ++at)
      EXPECT(memory->data[at] == 0);
    ++conv_resets;
  }
  EXPECT(conv_layer_of(memory, 1) < 0);
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clEnqueueCopyBuffer(
    cl_command_queue queue, cl_mem source, cl_mem destination,
    size_t source_offset, size_t destination_offset, size_t size, cl_uint waits,
    const cl_event *list, cl_event *event) {
  int layer;
  (void)list;
  check_transfer(queue, source, source_offset, size, source->data, waits);
  check_transfer(queue, destination, destination_offset, size,
                 destination->data, waits);
  EXPECT(!event && source != destination);
  /* Only a conv state is copied, whole, from its present to its past. */
  layer = conv_layer_of(source, 1);
  EXPECT(layer >= 0 && conv_layer_of(destination, 0) == layer);
  EXPECT(!source_offset && !destination_offset && size == source->size &&
         size == CONV_FLOATS * sizeof(float));
  memcpy(destination->data, source->data, size);
  ++conv_copies;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_program CL_API_CALL clCreateProgramWithSource(
    cl_context context, cl_uint count, const char **strings,
    const size_t *lengths, cl_int *error) {
  struct _cl_program *program = calloc(1, sizeof(*program));
  EXPECT(context->live && count == 1 && !lengths);
  EXPECT(!strcmp(strings[0], "argmax.cl"));
  program->live = 1;
  ++live_objects;
  *error = CL_SUCCESS;
  return program;
}

CL_API_ENTRY cl_int CL_API_CALL
clBuildProgram(cl_program program, cl_uint count, const cl_device_id *devices,
               const char *options,
               void(CL_CALLBACK *notify)(cl_program, void *), void *user) {
  EXPECT(program->live && !count && !devices && !options && !notify && !user);
  program->built = 1;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_kernel CL_API_CALL clCreateKernel(cl_program program,
                                                  const char *name,
                                                  cl_int *error) {
  struct _cl_kernel *kernel = calloc(1, sizeof(*kernel));
  EXPECT(program->live && program->built);
  EXPECT(!strcmp(name, "lfm2_argmax"));
  kernel->live = 1;
  ++live_objects;
  *error = CL_SUCCESS;
  return kernel;
}

CL_API_ENTRY cl_int CL_API_CALL clSetKernelArg(cl_kernel kernel, cl_uint index,
                                               size_t size, const void *value) {
  EXPECT(kernel->live && index < 2 && size == sizeof(cl_mem) && value);
  memcpy(&kernel->args[index], value, sizeof(cl_mem));
  kernel->set[index] = 1;
  return CL_SUCCESS;
}

static cl_mem bound_memory(const char *name);
static void argmax_launched(cl_mem logits, cl_mem token);

CL_API_ENTRY cl_int CL_API_CALL clEnqueueNDRangeKernel(
    cl_command_queue queue, cl_kernel kernel, cl_uint dimensions,
    const size_t *offset, const size_t *global, const size_t *local,
    cl_uint waits, const cl_event *list, cl_event *event) {
  (void)list;
  EXPECT(queue == the_queue && kernel->live && dimensions == 1 && !offset);
  EXPECT(global[0] == 1 && local && local[0] == 1 && !waits && !event);
  EXPECT(kernel->set[0] && kernel->set[1]);
  /* ArgMax reads the logits the last run wrote. */
  EXPECT(kernel->args[0] == bound_memory("logits"));
  EXPECT(kernel->args[1]->live && kernel->args[1]->size == 4);
  argmax_launched(kernel->args[0], kernel->args[1]);
  return CL_SUCCESS;
}

#define RELEASE(type, object)                                                  \
  CL_API_ENTRY cl_int CL_API_CALL clRelease##type(object value) {              \
    EXPECT(value && value->live);                                              \
    value->live = 0;                                                           \
    --live_objects;                                                            \
    return CL_SUCCESS;                                                         \
  }
RELEASE(Context, cl_context)
RELEASE(CommandQueue, cl_command_queue)
RELEASE(Program, cl_program)
RELEASE(Kernel, cl_kernel)
RELEASE(MemObject, cl_mem)

/* ------------------------------------------------------------------------ */
/* Fake UdonONNX session.                                                   */

struct udononnxSession {
  int live;
};
struct binding {
  char name[32];
  cl_mem memory;
  int rank;
  int64_t dims[4], buffer_dims[4];
  int has_buffer_dims;
};
static struct udononnxSession fake_session;
static struct binding bindings[96];
static int binding_count, sessions;

/* What every run saw: its token and position. */
static int32_t run_tokens[32 * LFM2_CAPACITY];
static int64_t run_positions[32 * LFM2_CAPACITY];
static int runs;
/* The position of the session's last run (-1 before its first), and the
 * conv state that run wrote, per conv layer. */
static int64_t last_position;
static float written_conv[CONV_LAYERS][CONV_FLOATS];

udononnxStatus_t udononnxCreateSession(cl_context context,
                                       cl_command_queue queue,
                                       const char *model,
                                       udononnxSession_t **session) {
  EXPECT(context->live && queue == the_queue);
  EXPECT(model && !strcmp(model, "lfm2"));
  if (fake_session.live)
    return UDONONNX_STATUS_INVALID_STATE;
  fake_session.live = 1;
  ++sessions;
  binding_count = 0;
  last_position = -1;
  *session = &fake_session;
  return UDONONNX_STATUS_SUCCESS;
}

static udononnxStatus_t bind(udononnxSession_t *session, const char *name,
                             cl_mem memory, int rank, const int64_t *dims,
                             const int64_t *buffer_dims) {
  struct binding *entry = 0;
  int index;
  EXPECT(session == &fake_session && fake_session.live);
  EXPECT(name && memory && memory->live && rank >= 1 && rank <= 4 && dims);
  EXPECT(strlen(name) < sizeof(entry->name));
  for (index = 0; index < binding_count; ++index)
    if (!strcmp(bindings[index].name, name))
      entry = &bindings[index];
  if (!entry) {
    entry = &bindings[binding_count++];
    strcpy(entry->name, name);
  }
  entry->memory = memory;
  entry->rank = rank;
  memcpy(entry->dims, dims, sizeof(int64_t) * (size_t)rank);
  entry->has_buffer_dims = buffer_dims != 0;
  if (buffer_dims)
    memcpy(entry->buffer_dims, buffer_dims, sizeof(int64_t) * (size_t)rank);
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t udononnxBindInput(udononnxSession_t *session, const char *name,
                                   cl_mem memory, int rank, const int64_t *dims,
                                   const int64_t *buffer_dims) {
  return bind(session, name, memory, rank, dims, buffer_dims);
}

udononnxStatus_t udononnxBindOutput(udononnxSession_t *session,
                                    const char *name, cl_mem memory, int rank,
                                    const int64_t *dims,
                                    const int64_t *buffer_dims) {
  return bind(session, name, memory, rank, dims, buffer_dims);
}

static const struct binding *bound(const char *name) {
  int index;
  for (index = 0; index < binding_count; ++index)
    if (!strcmp(bindings[index].name, name))
      return &bindings[index];
  return 0;
}

static cl_mem bound_memory(const char *name) {
  const struct binding *entry = bound(name);
  EXPECT(entry);
  return entry->memory;
}

/* The conv layer index (0..9) whose past (present 0) or present (present 1)
 * state is bound to `memory`, or -1. */
static int conv_layer_of(cl_mem memory, int present) {
  char name[32];
  int layer;
  for (layer = 0; layer < CONV_LAYERS; ++layer) {
    const struct binding *entry;
    snprintf(name, sizeof(name), "%s.%d",
             present ? "present_conv" : "past_conv", conv_layers[layer]);
    entry = bound(name);
    if (entry && entry->memory == memory)
      return layer;
  }
  return -1;
}

/* Whether `name` is bound with `rank` and `dims` in a buffer laid out as
 * `layout` (0: as dims). */
static int bound_as(const char *name, int rank, const int64_t *dims,
                    const int64_t *layout) {
  const struct binding *entry = bound(name);
  if (!entry || entry->rank != rank ||
      memcmp(entry->dims, dims, sizeof(int64_t) * (size_t)rank))
    return 0;
  if (!layout)
    return !entry->has_buffer_dims;
  return entry->has_buffer_dims &&
         !memcmp(entry->buffer_dims, layout, sizeof(int64_t) * (size_t)rank);
}

/* Checks the bindings of a run and returns its position. */
static int64_t check_run_bindings(void) {
  static const int64_t token[2] = {1, 1}, logits[3] = {1, 1, LOGITS},
                       conv[3] = {1, 2048, 3},
                       mask_layout[2] = {1, LFM2_CAPACITY},
                       cache_layout[4] = {1, 8, LFM2_CAPACITY, 64};
  const struct binding *mask = bound("attention_mask");
  int64_t position, mask_dims[2], past[4], present[4], one;
  char name[32];
  int layer, kind;
  EXPECT(mask && mask->rank == 2 && mask->dims[1] >= 1 &&
         mask->dims[1] <= LFM2_CAPACITY);
  position = mask->dims[1] - 1;
  mask_dims[0] = 1;
  mask_dims[1] = position + 1;
  past[0] = present[0] = 1;
  past[1] = present[1] = 8;
  past[2] = position;
  present[2] = position + 1;
  past[3] = present[3] = 64;
  EXPECT(bound_as("input_ids", 2, token, 0));
  EXPECT(bound_as("position_ids", 2, token, 0));
  EXPECT(bound_as("logits", 3, logits, 0));
  EXPECT(bound_as("attention_mask", 2, mask_dims, mask_layout));
  EXPECT(bound("logits")->memory->size == LOGITS * sizeof(float));
  EXPECT(mask->memory->size == LFM2_CAPACITY * sizeof(int64_t));
  for (layer = 0; layer < ATTENTION_LAYERS; ++layer)
    for (kind = 0; kind < 2; ++kind) {
      const struct binding *input, *output;
      snprintf(name, sizeof(name), "past_key_values.%d.%s",
               attention_layers[layer], kind ? "value" : "key");
      EXPECT(bound_as(name, 4, past, cache_layout));
      input = bound(name);
      snprintf(name, sizeof(name), "present.%d.%s", attention_layers[layer],
               kind ? "value" : "key");
      EXPECT(bound_as(name, 4, present, cache_layout));
      output = bound(name);
      /* The past is the leading block of the present's buffer, a buffer of
       * the whole capacity of its own. */
      EXPECT(input->memory == output->memory);
      EXPECT(input->memory->size ==
             (size_t)LFM2_CAPACITY * 8 * 64 * sizeof(float));
    }
  for (layer = 0; layer < CONV_LAYERS; ++layer) {
    const struct binding *input, *output;
    snprintf(name, sizeof(name), "past_conv.%d", conv_layers[layer]);
    EXPECT(bound_as(name, 3, conv, 0));
    input = bound(name);
    snprintf(name, sizeof(name), "present_conv.%d", conv_layers[layer]);
    EXPECT(bound_as(name, 3, conv, 0));
    output = bound(name);
    /* The past and the present conv state are separate buffers. */
    EXPECT(input->memory != output->memory);
    EXPECT(input->memory->size == CONV_FLOATS * sizeof(float));
    EXPECT(output->memory->size == CONV_FLOATS * sizeof(float));
  }
  EXPECT(binding_count == 3 + 2 * CONV_LAYERS + 1 + 2 * 2 * ATTENTION_LAYERS);
  /* The mask holds a one for every position of the run. */
  for (one = 0; one <= position; ++one) {
    int64_t value;
    memcpy(&value, mask->memory->data + one * sizeof(int64_t), sizeof(value));
    EXPECT(value == 1);
  }
  return position;
}

/* The conv state is that of the tokens before the run: zero at position 0,
 * otherwise what the previous run (at the previous position) wrote. Then
 * the run writes a new one. */
static void run_conv_state(int64_t position, int64_t token) {
  char name[32];
  int layer, index;
  EXPECT(position == 0 || position == last_position + 1);
  for (layer = 0; layer < CONV_LAYERS; ++layer) {
    const float *past;
    float *present;
    snprintf(name, sizeof(name), "past_conv.%d", conv_layers[layer]);
    past = (const float *)bound_memory(name)->data;
    snprintf(name, sizeof(name), "present_conv.%d", conv_layers[layer]);
    present = (float *)bound_memory(name)->data;
    for (index = 0; index < CONV_FLOATS; ++index)
      EXPECT(position ? past[index] == written_conv[layer][index]
                      : past[index] == 0.0f);
    for (index = 0; index < CONV_FLOATS; ++index)
      written_conv[layer][index] = present[index] =
          (float)(runs + 1) + (float)token * 0.5f + (float)layer +
          (float)(index % 7);
  }
  last_position = position;
}

static const struct turn *current;
static int launches;

/* The logits of a run: the script's next token is the largest of the token
 * IDs, ties go to the lower ID, and larger logits past the token IDs must
 * be ignored. Without a script the largest is token 0. */
static void write_logits(void) {
  float *logits = (float *)bound_memory("logits")->data;
  int32_t chosen = 0;
  int index;
  if (current && launches < current->script_count)
    chosen = current->script[launches];
  for (index = 0; index < LOGITS; ++index)
    logits[index] = -1.0f - (float)(index % 13);
  logits[chosen] = 2.0f;
  logits[TOKENS - 1 > chosen ? TOKENS - 1 : chosen] = 2.0f;
  logits[TOKENS] = 5.0f;
  logits[LOGITS - 1] = 9.0f;
}

udononnxStatus_t udononnxRun(udononnxSession_t *session) {
  int64_t position, token, uploaded;
  EXPECT(session == &fake_session && fake_session.live);
  position = check_run_bindings();
  memcpy(&token, bound_memory("input_ids")->data, sizeof(token));
  memcpy(&uploaded, bound_memory("position_ids")->data, sizeof(uploaded));
  EXPECT(uploaded == position);
  EXPECT(token >= 0 && token < TOKENS);
  EXPECT(runs < 32 * LFM2_CAPACITY);
  run_conv_state(position, token);
  write_logits();
  run_tokens[runs] = (int32_t)token;
  run_positions[runs] = position;
  ++runs;
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t udononnxReleaseSession(udononnxSession_t *session) {
  EXPECT(session == &fake_session && fake_session.live);
  fake_session.live = 0;
  binding_count = 0;
  return UDONONNX_STATUS_SUCCESS;
}

/* ------------------------------------------------------------------------ */
/* The ArgMax script and the streamed text it observes.                     */

static int32_t chunk[512];
static udon_int32_array_native_t chunk_array = {chunk, 512};

/* While Generate runs, the text streamed so far is exactly what Hugging Face
 * decodes from the bytes that can no longer change. The real kernel selects
 * the script's token from the logits of the last run. */
static void argmax_launched(cl_mem logits, cl_mem token) {
  int32_t count, index;
  uint32_t value;
  EXPECT(current && launches < current->script_count);
  count = read_streamed_text(&chunk_array, 0);
  EXPECT(count == current->stable_lengths[launches]);
  for (index = 0; index < count; ++index)
    EXPECT(chunk[index] ==
           current->stable_units[current->stable_offsets[launches] + index]);
  lfm2_argmax((const float *)logits->data, (uint *)token->data);
  memcpy(&value, token->data, sizeof(value));
  EXPECT(value == (uint32_t)current->script[launches]);
  ++launches;
}

/* ------------------------------------------------------------------------ */

static int32_t tokens[64];
static udon_int32_array_native_t tokens_array = {tokens, 64};
static udon_int32_array_native_t short_array = {tokens, 1};

/* Tokenizes a message; returns the number of ContinueMessage calls or
 * -status. */
static int32_t tokenize_units(const uint16_t *units, int32_t length) {
  static udon_string_native_t text;
  int32_t calls = 0, result;
  text.data = units;
  text.length = length;
  EXPECT(begin_message(&text) == UDONONNX_STATUS_SUCCESS);
  /* Nothing is ready until the message was tokenized. */
  EXPECT(generate() == UDONONNX_STATUS_INVALID_STATE);
  do {
    result = continue_message();
    ++calls;
  } while (result == 1);
  return result ? result : calls;
}

static int32_t tokenize(const struct turn *turn) {
  return tokenize_units(turn->user, turn->user_length);
}

/* Generates the reply to the tokenized message of `turn`. The first `skip`
 * runs of the turn already ran: the closing tokens of the previous reply
 * when the conversation was restored from a committed history. */
static void generate_turn(const struct turn *turn, int skip) {
  int32_t index, count;
  int first = runs, copies = conv_copies, resets = conv_resets;
  current = turn;
  launches = 0;
  EXPECT(generate() == UDONONNX_STATUS_SUCCESS);
  current = 0;
  /* The ArgMax ran once per reply token. */
  EXPECT(launches == turn->reply_count);
  /* The closing tokens, the message, then every reply token but the last,
   * each at the next position, each followed by the conv state copies. */
  EXPECT(runs - first == turn->run_count - skip);
  for (index = skip; index < turn->run_count; ++index) {
    EXPECT(run_tokens[first + index - skip] == turn->runs[index]);
    EXPECT(run_positions[first + index - skip] == turn->first_position + index);
  }
  EXPECT(conv_copies - copies == (runs - first) * CONV_LAYERS);
  EXPECT(conv_resets == resets);
  EXPECT(read_generated_tokens(&short_array) ==
         (turn->reply_count > 1 ? -UDONONNX_STATUS_INVALID_VALUE : 1));
  EXPECT(read_generated_tokens(&tokens_array) == turn->reply_count);
  for (index = 0; index < turn->reply_count; ++index)
    EXPECT(tokens[index] == turn->script[index]);
  /* The streamed text is the whole reply now. */
  count = read_streamed_text(&chunk_array, 0);
  EXPECT(count == turn->final_count);
  for (index = 0; index < count; ++index)
    EXPECT(chunk[index] == turn->final_units[index]);
  EXPECT(read_streamed_text(&chunk_array, (uint32_t)count) == 0);
  EXPECT(read_streamed_text(&chunk_array, (uint32_t)count + 1) ==
         -UDONONNX_STATUS_INVALID_VALUE);
  if (count > 1) {
    EXPECT(read_streamed_text(&chunk_array, 1) == count - 1);
    EXPECT(chunk[0] == turn->final_units[1]);
    EXPECT(read_streamed_text(&short_array, 1) == 1);
  }
}

static void run_turn(const struct turn *turn, int skip) {
  int first = runs, copies = conv_copies;
  if (turn->too_long_length) {
    /* A message beyond the capacity fails and changes nothing. */
    EXPECT(tokenize_units(turn->too_long, turn->too_long_length) ==
           -UDONONNX_STATUS_CAPACITY_EXCEEDED);
    EXPECT(generate() == UDONONNX_STATUS_INVALID_STATE);
    EXPECT(runs == first && conv_copies == copies);
  }
  EXPECT(tokenize(turn) > 1);
  generate_turn(turn, skip);
}

/* ------------------------------------------------------------------------ */
/* Conversation sync: ReadConversationTokens on one Host session, then      */
/* RestoreConversation on another.                                          */

static int32_t history[LFM2_CAPACITY + 1];
static udon_int32_array_native_t history_array = {history, LFM2_CAPACITY + 1};
static int32_t restored[LFM2_CAPACITY + 1];
static udon_int32_array_native_t restored_array = {restored, LFM2_CAPACITY + 1};

/* The committed history is `expected`, or no longer fits the capacity. */
static void expect_history(const int32_t *expected, int count) {
  int index;
  if (count > LFM2_CAPACITY) {
    EXPECT(read_conversation_tokens(&history_array) ==
           -UDONONNX_STATUS_CAPACITY_EXCEEDED);
    return;
  }
  EXPECT(read_conversation_tokens(&history_array) == count);
  for (index = 0; index < count; ++index)
    EXPECT(history[index] == expected[index]);
}

/* Restores tokens[0, count). A history that extends the tokens the Host ran
 * (`kept` of them) runs only the rest. Any other history resets every conv
 * state (`reset`) and runs from position 0 (`kept` 0). Each run is followed
 * by the conv state copies, and the history is then `tokens`. The last
 * reply is gone. */
static void restore(const int32_t *tokens, int count, int kept, int reset) {
  int first = runs, copies = conv_copies, resets = conv_resets, index;
  EXPECT(!reset || !kept);
  if (count)
    memcpy(restored, tokens, sizeof(int32_t) * (size_t)count);
  EXPECT(restore_conversation(&restored_array, count) ==
         UDONONNX_STATUS_SUCCESS);
  EXPECT(conv_resets - resets == (reset ? CONV_LAYERS : 0));
  EXPECT(runs - first == count - kept);
  for (index = kept; index < count; ++index) {
    EXPECT(run_tokens[first + index - kept] == tokens[index]);
    EXPECT(run_positions[first + index - kept] == index);
  }
  EXPECT(conv_copies - copies == (count - kept) * CONV_LAYERS);
  expect_history(tokens, count);
  EXPECT(read_generated_tokens(&tokens_array) == 0);
  EXPECT(read_streamed_text(&chunk_array, 0) == 0);
}

/* An invalid restore fails with `status` and changes nothing. */
static void reject_restore(udon_int32_array_t tokens, int32_t count,
                           udononnxStatus_t status) {
  int first = runs, copies = conv_copies, resets = conv_resets;
  EXPECT(restore_conversation(tokens, count) == status);
  EXPECT(runs == first && conv_copies == copies && conv_resets == resets);
}

/* The first three turns of a conversation: the history after the first
 * ends with one closing token, the one after the second with two. */
static void sync_conversation(const struct turn *turns) {
  const struct turn *one = &turns[0], *two = &turns[1], *three = &turns[2];
  int kept = one->history_count;
  int ran = two->history_count - three->closing_count;
  EXPECT(two->closing_count == 1 && three->closing_count == 2);
  /* The Host session that generates the first turn. */
  EXPECT(initialize() == UDONONNX_STATUS_SUCCESS);
  run_turn(one, 0);
  expect_history(one->history, one->history_count);
  EXPECT(dispose() == UDONONNX_STATUS_SUCCESS);

  /* A new Host session restores that history; a message begun before is
   * dropped. Its conv state is still the zero state of Initialize. Then the
   * second turn runs as if the conversation continued, without the closing
   * tokens that already ran. */
  EXPECT(initialize() == UDONONNX_STATUS_SUCCESS);
  expect_history(0, 0);
  EXPECT(tokenize(one) > 1);
  restore(one->history, one->history_count, 0, 0);
  EXPECT(generate() == UDONONNX_STATUS_INVALID_STATE);
  run_turn(two, two->closing_count);
  expect_history(two->history, two->history_count);

  /* A shorter history cannot rewind the conv state: it resets and replays
   * from position 0, and the second turn then runs exactly as before. */
  restore(one->history, one->history_count, 0, 1);
  run_turn(two, two->closing_count);
  /* A longer history that extends the Host's runs only the rest: after the
   * history of the first turn, and after the second turn's runs (only the
   * closing tokens). The same history again runs nothing. */
  restore(one->history, one->history_count, 0, 1);
  restore(two->history, two->history_count, kept, 0);
  restore(two->history, two->history_count, two->history_count, 0);
  restore(one->history, one->history_count, 0, 1);
  run_turn(two, two->closing_count);
  restore(two->history, two->history_count, ran, 0);
  /* A history of the same length that differs in the middle replays from
   * position 0, and so does the first turn's history after it. */
  restore(diverged, DIVERGED_COUNT, 0, 1);
  restore(one->history, one->history_count, 0, 1);
  restore(two->history, two->history_count, kept, 0);

  /* Invalid histories and reads change nothing, not even the message that
   * is ready. Token IDs stop at 64400 although the logits are wider. */
  EXPECT(tokenize(three) > 1);
  memcpy(restored, two->history, sizeof(int32_t) * (size_t)two->history_count);
  restored[1] = TOKENS;
  reject_restore(&restored_array, two->history_count,
                 UDONONNX_STATUS_INVALID_VALUE);
  restored[1] = LOGITS - 1;
  reject_restore(&restored_array, two->history_count,
                 UDONONNX_STATUS_INVALID_VALUE);
  restored[1] = -1;
  reject_restore(&restored_array, two->history_count,
                 UDONONNX_STATUS_INVALID_VALUE);
  restored[1] = two->history[1];
  reject_restore(&restored_array, -1, UDONONNX_STATUS_INVALID_VALUE);
  reject_restore(&short_array, 2, UDONONNX_STATUS_INVALID_VALUE);
  reject_restore(&restored_array, LFM2_CAPACITY + 1,
                 UDONONNX_STATUS_CAPACITY_EXCEEDED);
  EXPECT(read_conversation_tokens(&short_array) ==
         -UDONONNX_STATUS_INVALID_VALUE);
  expect_history(two->history, two->history_count);
  generate_turn(three, three->closing_count);
  expect_history(three->history, three->history_count);

  /* The last token ID is a valid history token. */
  memcpy(restored, two->history, sizeof(int32_t) * (size_t)two->history_count);
  restored[two->history_count] = TOKENS - 1;
  restore(restored, two->history_count + 1, 0, 1);

  /* Count 0 starts a new conversation: a reset, then the first message
   * again from position 0. */
  restore(0, 0, 0, 1);
  run_turn(one, 0);
  expect_history(one->history, one->history_count);
  EXPECT(dispose() == UDONONNX_STATUS_SUCCESS);
  EXPECT(live_objects == 0 && !fake_session.live);
}

int main(void) {
  int index;
  /* Nothing works before Initialize. */
  EXPECT(begin_message(0) == UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(continue_message() == -UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(generate() == UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(read_streamed_text(&chunk_array, 0) ==
         -UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(read_generated_tokens(&tokens_array) ==
         -UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(read_conversation_tokens(&history_array) ==
         -UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(restore_conversation(&restored_array, 0) ==
         UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(dispose() == UDONONNX_STATUS_NOT_INITIALIZED);

  for (index = 0; index < CONVERSATIONS; ++index) {
    const struct conversation *conversation = &conversations[index];
    int turn, resets = conv_resets;
    EXPECT(initialize() == UDONONNX_STATUS_SUCCESS);
    EXPECT(initialize() == UDONONNX_STATUS_INVALID_STATE);
    /* The context, the queue, 5 + 12 + 20 buffers, the program and the
     * kernel. */
    EXPECT(live_objects == 2 + 5 + 2 * ATTENTION_LAYERS + 2 * CONV_LAYERS + 2);
    /* The token, its position, the logits and every conv state are bound
     * once; the conv state starts at zero. */
    EXPECT(sessions == index + 1 && binding_count == 3 + 2 * CONV_LAYERS);
    EXPECT(conv_resets - resets == CONV_LAYERS);
    EXPECT(continue_message() == -UDONONNX_STATUS_INVALID_STATE);
    EXPECT(generate() == UDONONNX_STATUS_INVALID_STATE);
    EXPECT(read_streamed_text(&chunk_array, 0) == 0);
    EXPECT(read_generated_tokens(&tokens_array) == 0);
    expect_history(0, 0);
    for (turn = 0; turn < conversation->turn_count; ++turn) {
      const struct turn *each = &conversation->turns[turn];
      run_turn(each, 0);
      expect_history(each->history, each->history_count);
    }
    if (conversation->overflow) {
      /* A message beyond the capacity fails and changes nothing. */
      int before = runs;
      EXPECT(tokenize(conversation->overflow) ==
             -UDONONNX_STATUS_CAPACITY_EXCEEDED);
      EXPECT(generate() == UDONONNX_STATUS_INVALID_STATE);
      EXPECT(runs == before);
      EXPECT(read_generated_tokens(&tokens_array) ==
             conversation->turns[conversation->turn_count - 1].reply_count);
    }
    EXPECT(dispose() == UDONONNX_STATUS_SUCCESS);
    EXPECT(live_objects == 0 && !fake_session.live);
    EXPECT(dispose() == UDONONNX_STATUS_NOT_INITIALIZED);
    EXPECT(begin_message(0) == UDONONNX_STATUS_NOT_INITIALIZED);
  }
  sync_conversation(conversations[0].turns);
  EXPECT(read_conversation_tokens(&history_array) ==
         -UDONONNX_STATUS_NOT_INITIALIZED);
  EXPECT(restore_conversation(&restored_array, 0) ==
         UDONONNX_STATUS_NOT_INITIALIZED);
  printf("lfm2_chat_host=passed conversations=%d runs=%d buffers=%d "
         "conv_copies=%d conv_resets=%d\n",
         CONVERSATIONS, runs, created_buffers, conv_copies, conv_resets);
  return 0;
}
