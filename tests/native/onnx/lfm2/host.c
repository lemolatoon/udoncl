/* Exercise the same cache binding and Device commands as the chat Host. */
#include "../../../../examples/lfm2-chat/lfm2_chat.c"

static float logits_row[LOGITS];

UDONCL_EXPORT int32_t capture_logit_row(int32_t token_id, int32_t greedy,
                                        int32_t select_next) {
  if (!initialized || token_id < 0 || (uint32_t)token_id >= TOKENS)
    return -(int32_t)UDONONNX_STATUS_INVALID_VALUE;
  udononnxStatus_t status = run_token(greedy ? selected : (uint32_t)token_id);
  if (status != UDONONNX_STATUS_SUCCESS)
    return -(int32_t)status;
  if (clEnqueueReadBuffer(queue, logits, CL_TRUE, 0, sizeof(logits_row),
                          logits_row, 0, 0, 0) != CL_SUCCESS)
    return -(int32_t)UDONONNX_STATUS_OPENCL_ERROR;
  if (select_next) {
    status = select_token();
    if (status != UDONONNX_STATUS_SUCCESS)
      return -(int32_t)status;
    return (int32_t)selected;
  }
  return 0;
}

UDONCL_EXPORT uint32_t logit_row_offset(void) {
  return (uint32_t)(uintptr_t)logits_row;
}
