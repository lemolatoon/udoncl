#ifndef VRC_RUNTIME_NATIVEHOST_DEVICE_H
#define VRC_RUNTIME_NATIVEHOST_DEVICE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int32_t udonclNativeDeviceOpen(const char *artifactDirectory);
uint32_t udonclNativeDeviceVirtualFrames(void);
void udonclNativeDeviceClose(void);

uint32_t __vrc_native_device_allocate(uint32_t logical, uint32_t bytes);
uint32_t __vrc_native_device_sequence_scratch(uint32_t resource,
                                              uint32_t bytes);
int32_t __vrc_native_device_release(uint32_t token);
int32_t __vrc_native_device_upload(uint32_t token, uint32_t offset,
                                   uint32_t bytes, uint32_t hostOffset);
int32_t __vrc_native_device_readback(uint32_t token, uint32_t offset,
                                     uint32_t bytes, uint32_t hostOffset);
int32_t __vrc_native_device_copy(uint32_t source, uint32_t destination,
                                 uint32_t sourceOffset,
                                 uint32_t destinationOffset, uint32_t bytes);
int32_t __vrc_native_device_fill(uint32_t token, uint32_t offset,
                                 uint32_t bytes, uint32_t hostOffset,
                                 uint32_t patternBytes);
int32_t __vrc_native_device_dispatch(uint32_t kernel, const uint32_t *args,
                                     uint32_t count);
int32_t __vrc_native_device_wait(int32_t ticket);
void *__vrc_native_device_async(int32_t ticket);
int32_t __vrc_native_device_flush(void);
int32_t __vrc_native_device_checkpoint(void);

#ifdef __cplusplus
}
#endif

#endif
