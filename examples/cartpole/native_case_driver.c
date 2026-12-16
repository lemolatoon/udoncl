#include "../../tests/native/support/fixture_main.c"

int32_t initialize(void);
int32_t run(void);
int32_t dispose(void);
int32_t fixture_write_observation(int32_t index);
int32_t fixture_read_logits(int32_t index);

int32_t fixture_run(int32_t count) {
  int32_t status = initialize();
  if (status != 0)
    return status;
  for (int32_t index = 0; index < count; ++index) {
    status = fixture_write_observation(index);
    if (status != 0)
      break;
    status = run();
    if (status != 0)
      break;
    status = fixture_read_logits(index);
    if (status != 0)
      break;
  }
  const int32_t released = dispose();
  return status == 0 ? released : status;
}
