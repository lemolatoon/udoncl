#ifndef VRC_RUNTIME_NATIVEHOST_ARENA_H
#define VRC_RUNTIME_NATIVEHOST_ARENA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int32_t __vrc_native_host_reset(const void *image, uint32_t size);
uint32_t __vrc_native_host_enter(void);
uint32_t __vrc_native_host_alloca(uint32_t frame, uint32_t size,
                                  uint32_t alignment);
void __vrc_native_host_release(uint32_t frame);
uint64_t __vrc_native_host_load(uint32_t offset, uint32_t size,
                                uint32_t alignment);
void __vrc_native_host_store(uint32_t offset, uint64_t value, uint32_t size,
                             uint32_t alignment);
void __vrc_native_host_copy(uint32_t destination, uint32_t source,
                            uint32_t size);
void __vrc_native_host_move(uint32_t destination, uint32_t source,
                            uint32_t size);
void __vrc_native_host_fill(uint32_t destination, uint32_t value,
                            uint32_t size);
int32_t __vrc_native_host_read_bytes(uint32_t offset, void *dst, uint32_t size);
int32_t __vrc_native_host_write_bytes(uint32_t offset, const void *src,
                                      uint32_t size);

#ifdef __cplusplus
}
#endif

#endif
