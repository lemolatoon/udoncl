// A natively compiled Host C program that uses UdonONNX sessions runs on
// this: the program is linked with the real UdonONNX runtime
// (udononnxruntime.c), the OpenCL AOT runtime (OpenCLAOT.c, DeviceMemory.c)
// and the UdonDNN, UdonATen and UdonBLAS Host libraries, and
// onnx_native_host.cpp supplies what Udon would:
//
// - the __vrc_opencl_* intrinsics of the OpenCL AOT runtime, over buffers
//   of 32-bit words in memory: every buffer, transfer, copy and fill
//   completes at issue, and the library kernels the runtime dispatches run
//   as their CPU builds (only udonaten_normal is supported; the others
//   return CL_INVALID_OPERATION);
// - the generated dispatchers of the model Host (udononnxGeneratedGetModel,
//   Create, BindMemory, Run and Dispose), replayed from the model files of
//   onnx_native_models.py: Create runs the model's Create commands, Run
//   copies each bound input into the buffer the recorded run reads, runs the
//   Run commands (onnx_trace_executor.h: synthesized kernels on the native
//   fragment renderer, library kernels as CPU builds) and copies each output
//   out to the bound buffer, and Dispose drops the model's buffers.
//
// The models are the registry in the order onnxNativeHostLoadModels reads them;
// each one's graph_id is its index. A tensor with a dynamic axis is not
// supported.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif
/* Reads the `count` model files at `paths` into the registry; 0 on success,
 * -1 (with the reason on stderr) for an unreadable or malformed one. Call
 * it before the program creates a session. */
int onnxNativeHostLoadModels(const char *const *paths, int count);
/* The trace commands run so far (dispatches) and the draws among them. */
unsigned onnxNativeHostDispatches(void);
unsigned onnxNativeHostDraws(void);
/* The draws of library kernels from their Unity HLSL among them (0 where
 * their CPU builds run: on WARP unless UDONCL_NATIVE_LIBRARY_GPU=1, and
 * with UDONCL_NATIVE_LIBRARY_GPU=0). */
unsigned onnxNativeHostLibraryDraws(void);
/* The whole buffers the resident Device memory uploaded to the GPU and read
 * back from it (onnx_trace_executor.h; both 0 with UDONCL_NATIVE_RESIDENT=0,
 * where every draw moves its inputs and output). */
unsigned onnxNativeHostUploads(void);
unsigned onnxNativeHostReadbacks(void);
/* The native renderer's device ("none" before the first draw session). */
const char *onnxNativeHostDeviceName(void);
#ifdef __cplusplus
}
#endif
