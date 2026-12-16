#include "Arena.h"
#include "Objects.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace {
[[noreturn]] void invalid(const char *message) {
  std::fprintf(stderr, "native Host arena: %s\n", message);
  std::abort();
}

struct Allocation {
  uint32_t offset;
  uint32_t size;
};

class Arena {
public:
  int32_t reset(const void *image, uint32_t size) {
    std::lock_guard lock(mutex);
    if (!image || size < 4 || !frames.empty())
      return -1;
    const auto *bytes = static_cast<const unsigned char *>(image);
    try {
      memory.assign(bytes, bytes + size);
    } catch (...) {
      return -1;
    }
    freeBlocks.clear();
    nextFrame = 1;
    return 0;
  }

  uint32_t enter() {
    std::lock_guard lock(mutex);
    if (!nextFrame)
      invalid("too many simultaneous invocation identities");
    uint32_t frame = nextFrame++;
    frames.try_emplace(frame);
    return frame;
  }

  uint32_t allocate(uint32_t frame, uint32_t size, uint32_t alignment) {
    std::lock_guard lock(mutex);
    auto allocations = frames.find(frame);
    if (allocations == frames.end() || !size || !powerOfTwo(alignment))
      invalid("invalid automatic allocation");
    for (auto block = freeBlocks.begin(); block != freeBlocks.end(); ++block) {
      uint64_t offset = aligned(block->first, alignment);
      uint64_t end = uint64_t(block->first) + block->second;
      if (offset + size > end)
        continue;
      uint32_t begin = block->first;
      freeBlocks.erase(block);
      if (offset != begin)
        freeBlocks.emplace(begin, static_cast<uint32_t>(offset - begin));
      if (offset + size != end)
        freeBlocks.emplace(static_cast<uint32_t>(offset + size),
                           static_cast<uint32_t>(end - offset - size));
      allocations->second.push_back({static_cast<uint32_t>(offset), size});
      return static_cast<uint32_t>(offset);
    }
    uint64_t offset = aligned(memory.size(), alignment);
    if (offset + size > UINT32_MAX)
      invalid("automatic allocation exceeds the 32-bit byte arena");
    memory.resize(offset + size);
    allocations->second.push_back({static_cast<uint32_t>(offset), size});
    return static_cast<uint32_t>(offset);
  }

  void release(uint32_t frame) {
    std::lock_guard lock(mutex);
    auto allocations = frames.find(frame);
    if (allocations == frames.end())
      invalid("unknown automatic allocation scope");
    for (Allocation allocation : allocations->second)
      releaseBlock(allocation);
    frames.erase(allocations);
  }

  uint64_t load(uint32_t offset, uint32_t size, uint32_t alignment) {
    std::lock_guard lock(mutex);
    if (size > sizeof(uint64_t))
      invalid("unsupported load size");
    const unsigned char *source = access(offset, size, alignment);
    uint64_t value = 0;
    for (uint32_t byte = 0; byte < size; ++byte)
      value |= uint64_t(source[byte]) << (byte * 8);
    return value;
  }

  void store(uint32_t offset, uint64_t value, uint32_t size,
             uint32_t alignment) {
    std::lock_guard lock(mutex);
    if (size > sizeof(uint64_t))
      invalid("unsupported store size");
    unsigned char *destination = access(offset, size, alignment);
    for (uint32_t byte = 0; byte < size; ++byte)
      destination[byte] = static_cast<unsigned char>(value >> (byte * 8));
  }

  void move(uint32_t destination, uint32_t source, uint32_t size) {
    if (!size)
      return;
    std::lock_guard lock(mutex);
    std::memmove(access(destination, size, 1), access(source, size, 1), size);
  }

  void fill(uint32_t destination, uint32_t value, uint32_t size) {
    if (!size)
      return;
    std::lock_guard lock(mutex);
    std::memset(access(destination, size, 1), static_cast<int>(value & 255),
                size);
  }

  int32_t read(uint32_t offset, void *destination, uint32_t size) {
    if (!size)
      return 0;
    std::lock_guard lock(mutex);
    if (!destination || !validRange(offset, size))
      return -1;
    std::memcpy(destination, memory.data() + offset, size);
    return 0;
  }

  int32_t write(uint32_t offset, const void *source, uint32_t size) {
    if (!size)
      return 0;
    std::lock_guard lock(mutex);
    if (!source || !validRange(offset, size))
      return -1;
    std::memcpy(memory.data() + offset, source, size);
    return 0;
  }

  bool readUtf16(uint32_t offset, int32_t count, std::vector<uint16_t> &units) {
    if (count < 0)
      return false;
    if (!count)
      return true;
    std::lock_guard lock(mutex);
    uint32_t size = uint32_t(count) * 2;
    if (!validRange(offset, size))
      return false;
    units.resize(count);
    for (uint32_t i = 0; i < size; i += 2) {
      const unsigned char *word = memory.data() + offset + i;
      units[i / 2] = uint16_t(word[0]) | (uint16_t(word[1]) << 8);
    }
    return true;
  }

private:
  static bool powerOfTwo(uint32_t value) {
    return value && !(value & (value - 1));
  }

  static uint64_t aligned(uint64_t value, uint32_t alignment) {
    return (value + alignment - 1) & ~(uint64_t(alignment) - 1);
  }

  unsigned char *access(uint32_t offset, uint32_t size, uint32_t alignment) {
    if (!validRange(offset, size) || !powerOfTwo(alignment) ||
        offset % alignment)
      invalid("out-of-bounds or misaligned logical access");
    return memory.data() + offset;
  }

  bool validRange(uint32_t offset, uint32_t size) const {
    return offset >= 4 && uint64_t(offset) + size <= memory.size();
  }

  void releaseBlock(Allocation allocation) {
    uint32_t begin = allocation.offset;
    uint32_t end = begin + allocation.size;
    auto next = freeBlocks.lower_bound(begin);
    if (next != freeBlocks.begin()) {
      auto previous = std::prev(next);
      if (previous->first + previous->second == begin) {
        begin = previous->first;
        freeBlocks.erase(previous);
      }
    }
    if (next != freeBlocks.end() && next->first == end) {
      end += next->second;
      freeBlocks.erase(next);
    }
    freeBlocks.emplace(begin, end - begin);
  }

  std::mutex mutex;
  std::vector<unsigned char> memory;
  std::map<uint32_t, std::vector<Allocation>> frames;
  std::map<uint32_t, uint32_t> freeBlocks;
  uint32_t nextFrame = 1;
};

Arena arena;
} // namespace

int32_t __vrc_native_host_reset(const void *image, uint32_t size) {
  int32_t status = arena.reset(image, size);
  if (!status)
    vrc::native_host::resetObjects();
  return status;
}

uint32_t __vrc_native_string_from_utf16(uint32_t units, int32_t count) {
  std::vector<uint16_t> copy;
  try {
    if (arena.readUtf16(units, count, copy))
      return vrc::native_host::registerString(std::move(copy));
  } catch (...) {
    return 0;
  }
  return 0;
}

uint32_t __vrc_native_host_enter(void) { return arena.enter(); }

uint32_t __vrc_native_host_alloca(uint32_t frame, uint32_t size,
                                  uint32_t alignment) {
  return arena.allocate(frame, size, alignment);
}

void __vrc_native_host_release(uint32_t frame) { arena.release(frame); }

uint64_t __vrc_native_host_load(uint32_t offset, uint32_t size,
                                uint32_t alignment) {
  return arena.load(offset, size, alignment);
}

void __vrc_native_host_store(uint32_t offset, uint64_t value, uint32_t size,
                             uint32_t alignment) {
  arena.store(offset, value, size, alignment);
}

void __vrc_native_host_copy(uint32_t destination, uint32_t source,
                            uint32_t size) {
  arena.move(destination, source, size);
}

void __vrc_native_host_move(uint32_t destination, uint32_t source,
                            uint32_t size) {
  arena.move(destination, source, size);
}

void __vrc_native_host_fill(uint32_t destination, uint32_t value,
                            uint32_t size) {
  arena.fill(destination, value, size);
}

int32_t __vrc_native_host_read_bytes(uint32_t offset, void *destination,
                                     uint32_t size) {
  return arena.read(offset, destination, size);
}

int32_t __vrc_native_host_write_bytes(uint32_t offset, const void *source,
                                      uint32_t size) {
  return arena.write(offset, source, size);
}
