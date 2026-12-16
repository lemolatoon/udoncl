#include "host.c"

#if !defined(UDONCL_CARTPOLE_CASES) || UDONCL_CARTPOLE_CASES < 1
#error "Define UDONCL_CARTPOLE_CASES to the oracle case count."
#endif

static uint32_t input_words[UDONCL_CARTPOLE_CASES * 4];
static uint32_t output_words[UDONCL_CARTPOLE_CASES * 2];

UDONCL_EXPORT int32_t fixture_set_input(int32_t port, int32_t index,
                                        uint32_t word) {
  if (port != 0 || index < 0 || index >= UDONCL_CARTPOLE_CASES * 4)
    return CL_INVALID_VALUE;
  input_words[index] = word;
  return CL_SUCCESS;
}

UDONCL_EXPORT uint32_t fixture_get_output(int32_t index) {
  if (index < 0 || index >= UDONCL_CARTPOLE_CASES * 2)
    return 0;
  return output_words[index];
}

UDONCL_EXPORT int32_t fixture_write_observation(int32_t index) {
  if (index < 0 || index >= UDONCL_CARTPOLE_CASES)
    return CL_INVALID_VALUE;
  return clEnqueueWriteBuffer(queue, observation, CL_TRUE, 0,
                              4 * sizeof(uint32_t), input_words + index * 4, 0,
                              0, 0);
}

UDONCL_EXPORT int32_t fixture_read_logits(int32_t index) {
  if (index < 0 || index >= UDONCL_CARTPOLE_CASES)
    return CL_INVALID_VALUE;
  return clEnqueueReadBuffer(queue, logits, CL_TRUE, 0, 2 * sizeof(uint32_t),
                             output_words + index * 2, 0, 0, 0);
}
