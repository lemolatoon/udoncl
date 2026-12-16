#ifndef VRC_RUNTIME_NATIVEHOST_OBJECTS_H
#define VRC_RUNTIME_NATIVEHOST_OBJECTS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Private Native artifact wire. Managed references are opaque 32-bit IDs,
// separate from logical byte offsets. Zero is null.
uint32_t __vrc_native_string_from_utf16(uint32_t units, int32_t count);
int32_t __vrc_native_string_length(uint32_t handle);
int32_t __vrc_native_string_code_unit(uint32_t handle, int32_t index);
uint32_t __vrc_native_object_slot_load(uint32_t index);
void __vrc_native_object_slot_store(uint32_t index, uint32_t handle);
int32_t __vrc_native_i32_array_length(uint32_t handle);
int32_t __vrc_native_i32_array_get(uint32_t handle, int32_t index);
void __vrc_native_i32_array_set(uint32_t handle, int32_t index,
                                int32_t element);

// These adapters are for the machine-native artifact caller. The string owns a
// copy until the Host image is reset. An array borrows caller storage until
// unborrow, after all exported calls using it have returned.
uint32_t __vrc_native_string_import(const uint16_t *units, int32_t count);
uint32_t __vrc_native_i32_array_borrow(int32_t *elements, int32_t count);
int32_t __vrc_native_i32_array_unborrow(uint32_t handle);

#ifdef __cplusplus
}

#include <vector>

namespace vrc::native_host {
void resetObjects();
uint32_t registerString(std::vector<uint16_t> units);
} // namespace vrc::native_host
#endif

#endif
