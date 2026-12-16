#include "Objects.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>

namespace {
[[noreturn]] void invalid(const char *message) {
  std::fprintf(stderr, "native Host object: %s\n", message);
  std::abort();
}

struct Array {
  int32_t *elements;
  int32_t length;
};

struct Objects {
  std::mutex mutex;
  std::map<uint32_t, std::vector<uint16_t>> strings;
  std::map<uint32_t, Array> arrays;
  std::map<uint32_t, uint32_t> slots;
  // IDs are never reused, even after reset or the end of an array borrow.
  uint32_t next = 1;
};

Objects objects;

const std::vector<uint16_t> &getString(uint32_t handle) {
  auto string = objects.strings.find(handle);
  if (string == objects.strings.end())
    invalid("invalid string reference");
  return string->second;
}

const Array &getArray(uint32_t handle) {
  auto array = objects.arrays.find(handle);
  if (array == objects.arrays.end())
    invalid("invalid array reference");
  return array->second;
}

int32_t &arrayElement(const Array &array, int32_t index) {
  if (index < 0 || index >= array.length)
    invalid("array index out of bounds");
  return array.elements[index];
}
} // namespace

void vrc::native_host::resetObjects() {
  std::lock_guard lock(objects.mutex);
  objects.strings.clear();
  objects.arrays.clear();
  objects.slots.clear();
}

uint32_t vrc::native_host::registerString(std::vector<uint16_t> units) {
  std::lock_guard lock(objects.mutex);
  if (!objects.next)
    return 0;
  uint32_t handle = objects.next++;
  try {
    objects.strings.emplace(handle, std::move(units));
  } catch (...) {
    return 0;
  }
  return handle;
}

uint32_t __vrc_native_string_import(const uint16_t *units, int32_t count) {
  if (count < 0 || (count && !units))
    return 0;
  if (!count)
    return vrc::native_host::registerString({});
  try {
    return vrc::native_host::registerString({units, units + count});
  } catch (...) {
    return 0;
  }
}

int32_t __vrc_native_string_length(uint32_t handle) {
  if (!handle)
    return 0;
  std::lock_guard lock(objects.mutex);
  return static_cast<int32_t>(getString(handle).size());
}

int32_t __vrc_native_string_code_unit(uint32_t handle, int32_t index) {
  std::lock_guard lock(objects.mutex);
  const auto &string = getString(handle);
  if (index < 0 || static_cast<std::size_t>(index) >= string.size())
    invalid("string index out of bounds");
  return string[index];
}

uint32_t __vrc_native_object_slot_load(uint32_t index) {
  std::lock_guard lock(objects.mutex);
  auto slot = objects.slots.find(index);
  return slot == objects.slots.end() ? 0 : slot->second;
}

void __vrc_native_object_slot_store(uint32_t index, uint32_t handle) {
  std::lock_guard lock(objects.mutex);
  if (handle && !objects.strings.count(handle) && !objects.arrays.count(handle))
    invalid("invalid object reference assigned to slot");
  if (handle)
    objects.slots[index] = handle;
  else
    objects.slots.erase(index);
}

uint32_t __vrc_native_i32_array_borrow(int32_t *elements, int32_t count) {
  if (count < 0 || (count && !elements))
    return 0;
  std::lock_guard lock(objects.mutex);
  if (!objects.next)
    return 0;
  uint32_t handle = objects.next++;
  try {
    objects.arrays.emplace(handle, Array{elements, count});
  } catch (...) {
    return 0;
  }
  return handle;
}

int32_t __vrc_native_i32_array_unborrow(uint32_t handle) {
  std::lock_guard lock(objects.mutex);
  return objects.arrays.erase(handle) ? 0 : -1;
}

int32_t __vrc_native_i32_array_length(uint32_t handle) {
  if (!handle)
    return 0;
  std::lock_guard lock(objects.mutex);
  return getArray(handle).length;
}

int32_t __vrc_native_i32_array_get(uint32_t handle, int32_t index) {
  std::lock_guard lock(objects.mutex);
  return arrayElement(getArray(handle), index);
}

void __vrc_native_i32_array_set(uint32_t handle, int32_t index,
                                int32_t element) {
  std::lock_guard lock(objects.mutex);
  arrayElement(getArray(handle), index) = element;
}
