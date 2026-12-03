/* The CPU build of the normal_ Device kernel for onnx_native_host.cpp. Its
 * math macros (log, sin, cos, sqrt as their float versions) stay in this
 * file. */
#include <stddef.h>

size_t udonaten_normal_cpu_gid;
#include "../../libraries/udonaten/device/normal.cl"
