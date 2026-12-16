#include "udoncl/export.h"

#pragma push_macro("UDONCL_EXPORT")
#undef UDONCL_EXPORT
#define UDONCL_EXPORT static
#include "../../infrastructure/opencl_user_kernel/host.c"
#pragma pop_macro("UDONCL_EXPORT")

#include "udoncl/array.h"
#include "udoncl/string.h"

static udon_string_t message;
static udon_string_t saved_copy;

UDONCL_EXPORT int32_t begin_text(udon_string_t text) {
  if (!text || udonStringLength(text) != 3)
    return 1;
  uint16_t units[] = {0x4a, 0xdc00, 0};
  saved_copy = udonStringFromUtf16(units, 3);
  units[0] = 0;
  message = text;
  return !saved_copy || saved_copy == message;
}

UDONCL_EXPORT int32_t update_array(udon_int32_array_t destination,
                                   udon_string_t text) {
  if (!message)
    return 2;
  if (text != message || !destination || udonInt32ArrayLength(destination) != 8)
    return 3;
  const int32_t initial = udonInt32ArrayGet(destination, 0);
  const int32_t status = run_user_kernels(3, 2.0f, -3.0f);
  if (status)
    return status;
  udonInt32ArraySet(destination, 0, initial);
  for (int32_t i = 0; i < 3; ++i) {
    udonInt32ArraySet(destination, i + 1, udonStringCodeUnitAt(message, i));
    udonInt32ArraySet(destination, i + 4, udonStringCodeUnitAt(saved_copy, i));
  }
  udonInt32ArraySet(destination, 7, (int32_t)user_kernel_result(2));
  return 0;
}
