#include "../../../examples/sd/sd_vae.c"

static uint32_t image[3 * SD_IMAGE_SIDE * SD_IMAGE_SIDE];

UDONCL_EXPORT int32_t fixture_read_image(void) {
  return clEnqueueReadBuffer(queue, sample, CL_TRUE, 0, sizeof(image), image, 0,
                             0, 0);
}

UDONCL_EXPORT uint32_t fixture_get_output(int32_t index) {
  if (index < 0 || index >= 3 * SD_IMAGE_SIDE * SD_IMAGE_SIDE)
    return 0;
  return image[index];
}
