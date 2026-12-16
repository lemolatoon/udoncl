#include "Device.h"

#include "Arena.h"
#include "DeviceArtifact.h"

#include "mlir/ExecutionEngine/AsyncRuntime.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace {
using namespace vrc::native_host;
using namespace mlir::runtime;

void publish(AsyncValue *value, int32_t status) {
  std::memcpy(mlirAsyncRuntimeGetValueStorage(value), &status, sizeof(status));
  mlirAsyncRuntimeEmplaceValue(value);
}

void publishFromWorker(AsyncValue *value, int32_t status) {
  struct Completion {
    AsyncValue *value;
    int32_t status;
  };
  // Emplacing a value may resume generated Host code inline. That code can
  // synchronously wait for new Device work, so resume it outside our queue.
  mlirAsyncRuntimeExecute(new Completion{value, status}, [](void *context) {
    std::unique_ptr<Completion> completion(static_cast<Completion *>(context));
    publish(completion->value, completion->status);
  });
}

class Ticket {
public:
  void complete(int32_t status) {
    AsyncValue *value;
    {
      std::lock_guard lock(mutex);
      result = status;
      value = continuation;
    }
    ready.notify_all();
    if (value)
      publishFromWorker(value, status);
  }

  int32_t wait() {
    std::unique_lock lock(mutex);
    ready.wait(lock, [&] { return result.has_value(); });
    return *result;
  }

  AsyncValue *asAsync() {
    AsyncValue *value = mlirAsyncRuntimeCreateValue(sizeof(int32_t));
    std::optional<int32_t> status;
    {
      std::lock_guard lock(mutex);
      status = result;
      if (!status)
        continuation = value;
    }
    if (status)
      publish(value, *status);
    return value;
  }

private:
  std::mutex mutex;
  std::condition_variable ready;
  std::optional<int32_t> result;
  AsyncValue *continuation = nullptr;
};

enum class Completion { Ready, Deferred, Randomized };

Completion completionPolicy(const std::string &mode) {
  if (mode == "sync")
    return Completion::Ready;
  const char *value = std::getenv("UDONCL_NATIVE_COMPLETION");
  if (!value || std::string_view(value) == "deferred")
    return Completion::Deferred;
  if (std::string_view(value) == "ready")
    return Completion::Ready;
  if (std::string_view(value) == "randomized")
    return Completion::Randomized;
  throw std::runtime_error("Invalid UDONCL_NATIVE_COMPLETION");
}

uint64_t completionSeed() {
  const char *value = std::getenv("UDONCL_NATIVE_TEST_SEED");
  if (!value)
    return 0x55444f4e434c;
  uint64_t seed;
  const char *end = value + std::strlen(value);
  const auto [next, error] = std::from_chars(value, end, seed);
  if (error != std::errc{} || next != end)
    throw std::runtime_error("Invalid UDONCL_NATIVE_TEST_SEED");
  return seed;
}

enum class BufferAccess { Read, Write, GatherInput };

struct Buffer {
  uint32_t size;
  bool immutable;
  std::vector<uint32_t> words;

  size_t availableBytes(BufferAccess access) const {
    // A gather shader reads immutable tensors one whole word at a time.
    // The static tensor loader zero-initializes the bytes beyond its payload.
    if (access == BufferAccess::GatherInput && immutable)
      return words.size() * sizeof(uint32_t);
    return size;
  }

  uint8_t *at(uint32_t offset) {
    return reinterpret_cast<uint8_t *>(words.data()) + offset;
  }
};

class Device {
public:
  explicit Device(DeviceArtifact artifact);
  ~Device() { stop(); }
  void stop();
  uint32_t allocate(uint32_t bytes);
  uint32_t sequenceScratch(uint32_t resource, uint32_t bytes);

  using Action = std::function<int32_t(Device &)>;
  int32_t submit(Action action);
  std::shared_ptr<Ticket> take(int32_t ticket);
  int32_t release(uint32_t token);
  int32_t upload(uint32_t token, uint32_t offset,
                 const std::vector<uint8_t> &data);
  int32_t readback(uint32_t token, uint32_t offset, uint32_t bytes,
                   uint32_t hostOffset);
  int32_t copy(uint32_t source, uint32_t destination, uint32_t from,
               uint32_t to, uint32_t bytes);
  int32_t fill(uint32_t token, uint32_t offset, uint32_t bytes,
               const std::vector<uint8_t> &pattern);
  bool hasArguments(uint32_t kernel, uint32_t count) const;
  int32_t dispatch(uint32_t id, const std::vector<uint32_t> &args);
  uint32_t virtualFrames() const { return frames.load(); }
  int32_t checkpoint() {
    if (frames.load() == UINT32_MAX)
      return CL_OUT_OF_RESOURCES;
    ++frames;
    return 0;
  }

private:
  struct Work {
    Action action;
    std::shared_ptr<Ticket> ticket;
  };
  void run();
  Buffer &buffer(uint32_t token, uint32_t offset, size_t bytes,
                 BufferAccess access = BufferAccess::Read);
  uint32_t allocateBuffer(uint32_t bytes);
  void addBuffer(uint32_t token, Buffer buffer);

  Completion policy;
  std::mt19937_64 random;
  std::mutex resourceMutex, queueMutex;
  std::condition_variable queueReady;
  std::unordered_map<uint32_t, Buffer> buffers;
  std::unordered_map<uint32_t, uint32_t> sequenceScratchTokens;
  native_opencl::ResidentMemory memory;
  std::unordered_map<uint32_t, DeviceKernel> kernels;
  std::unique_ptr<native_opencl::Session> gather;
  std::unordered_map<uint32_t, std::unique_ptr<native_test::Runtime>>
      scalarKernels;
  std::unordered_map<int32_t, std::shared_ptr<Ticket>> tickets;
  std::deque<Work> queue;
  uint32_t nextBuffer = 1, nextTicket = 1;
  std::atomic<uint32_t> frames{1};
  bool stopping = false;
  std::thread worker;
};

Device::Device(DeviceArtifact artifact)
    : policy(completionPolicy(artifact.mode)), random(completionSeed()) {
  for (auto &tensor : artifact.tensors)
    addBuffer(tensor.token, {tensor.bytes, true, std::move(tensor.words)});
  std::vector<native_opencl::GatherBinding> bindings;
  for (auto &kernel : artifact.kernels) {
    const auto &binding = kernel.gather;
    if (kernel.isGather)
      bindings.push_back(binding);
    else
      scalarKernels.emplace(binding.id, std::make_unique<native_test::Runtime>(
                                            native_test::KernelBinding{
                                                binding.id, "_VRC_Arg1", 4, 1,
                                                1, "rgba8_unorm", false, false},
                                            binding.fragment, artifact.vertex));
    if (!kernels.try_emplace(binding.id, std::move(kernel)).second)
      throw std::runtime_error("Duplicate Native Device kernel ID");
  }
  if (!bindings.empty())
    gather = std::make_unique<native_opencl::Session>("", std::move(bindings),
                                                      artifact.vertex, &memory);
  worker = std::thread([this] { run(); });
}

void Device::stop() {
  {
    std::lock_guard lock(queueMutex);
    stopping = true;
  }
  queueReady.notify_all();
  if (worker.joinable())
    worker.join();
}

uint32_t Device::allocate(uint32_t bytes) {
  std::lock_guard lock(resourceMutex);
  return allocateBuffer(bytes);
}

uint32_t Device::sequenceScratch(uint32_t resource, uint32_t bytes) {
  if (!bytes)
    return 0;
  std::lock_guard lock(resourceMutex);
  // All stages at this compiler-assigned enqueue site share one private
  // buffer on the in-order queue. The Device owns it until close.
  auto &token = sequenceScratchTokens[resource];
  if (!token)
    token = allocateBuffer(bytes);
  auto buffer = buffers.find(token);
  return buffer != buffers.end() && buffer->second.size == bytes ? token : 0;
}

uint32_t Device::allocateBuffer(uint32_t bytes) {
  if (!bytes || nextBuffer > INT32_MAX)
    return 0;
  const uint32_t token = nextBuffer++;
  addBuffer(token,
            {bytes, false, std::vector<uint32_t>((uint64_t(bytes) + 3) / 4)});
  return token;
}

int32_t Device::submit(Action action) {
  auto state = std::make_shared<Ticket>();
  int32_t ticket = 0;
  {
    std::lock_guard lock(queueMutex);
    if (stopping)
      return CL_INVALID_OPERATION;
    const bool pending = policy == Completion::Deferred ||
                         (policy == Completion::Randomized && (random() & 1));
    if (pending) {
      if (nextTicket > INT32_MAX)
        return CL_OUT_OF_RESOURCES;
      ticket = int32_t(nextTicket++);
      tickets.emplace(ticket, state);
    }
    try {
      queue.push_back({std::move(action), state});
    } catch (...) {
      tickets.erase(ticket);
      throw;
    }
  }
  queueReady.notify_one();
  return ticket ? ticket : state->wait();
}

std::shared_ptr<Ticket> Device::take(int32_t ticket) {
  std::lock_guard lock(queueMutex);
  auto found = tickets.find(ticket);
  if (found == tickets.end())
    return {};
  auto state = std::move(found->second);
  tickets.erase(found);
  return state;
}

void Device::run() {
  for (;;) {
    Work work;
    {
      std::unique_lock lock(queueMutex);
      queueReady.wait(lock, [&] { return stopping || !queue.empty(); });
      if (queue.empty())
        return;
      work = std::move(queue.front());
      queue.pop_front();
    }
    int32_t status;
    try {
      std::lock_guard lock(resourceMutex);
      status = work.action(*this);
    } catch (int32_t error) {
      status = error;
    } catch (const std::exception &error) {
      std::fprintf(stderr, "Native Device operation: %s\n", error.what());
      status = CL_OUT_OF_RESOURCES;
    }
    work.ticket->complete(status);
  }
}

Buffer &Device::buffer(uint32_t token, uint32_t offset, size_t bytes,
                       BufferAccess access) {
  auto found = buffers.find(token);
  if (found == buffers.end() ||
      (access == BufferAccess::Write && found->second.immutable))
    throw int32_t(CL_INVALID_MEM_OBJECT);
  auto &buffer = found->second;
  const size_t available = buffer.availableBytes(access);
  if (offset > available || bytes > available - offset)
    throw int32_t(CL_INVALID_VALUE);
  return buffer;
}

void Device::addBuffer(uint32_t token, Buffer buffer) {
  auto [entry, inserted] = buffers.try_emplace(token, std::move(buffer));
  if (!inserted)
    throw std::runtime_error("Duplicate Native Device buffer token");
  try {
    memory.track(token, entry->second.words.data(), entry->second.words.size());
  } catch (...) {
    buffers.erase(entry);
    throw;
  }
}

int32_t Device::release(uint32_t token) {
  buffer(token, 0, 0, BufferAccess::Write);
  memory.forget(token);
  buffers.erase(token);
  return 0;
}

int32_t Device::upload(uint32_t token, uint32_t offset,
                       const std::vector<uint8_t> &data) {
  auto &target = buffer(token, offset, data.size(), BufferAccess::Write);
  memory.hostWrite(token, offset == 0 && data.size() == target.size);
  std::memcpy(target.at(offset), data.data(), data.size());
  return 0;
}

int32_t Device::readback(uint32_t token, uint32_t offset, uint32_t bytes,
                         uint32_t hostOffset) {
  auto &source = buffer(token, offset, bytes);
  memory.hostRead(token);
  return __vrc_native_host_write_bytes(hostOffset, source.at(offset), bytes)
             ? CL_INVALID_VALUE
             : 0;
}

int32_t Device::copy(uint32_t source, uint32_t destination, uint32_t from,
                     uint32_t to, uint32_t bytes) {
  auto &input = buffer(source, from, bytes);
  auto &output = buffer(destination, to, bytes, BufferAccess::Write);
  if (source == destination && from < to + uint64_t(bytes) &&
      to < from + uint64_t(bytes))
    return CL_MEM_COPY_OVERLAP;
  if ((from | to | bytes) % 4 == 0) {
    memory.copy(source, destination, from / 4, to / 4, bytes / 4);
  } else {
    memory.hostRead(source);
    memory.hostWrite(destination, to == 0 && bytes == output.size);
    std::memmove(output.at(to), input.at(from), bytes);
  }
  return 0;
}

int32_t Device::fill(uint32_t token, uint32_t offset, uint32_t bytes,
                     const std::vector<uint8_t> &pattern) {
  auto &target = buffer(token, offset, bytes, BufferAccess::Write);
  bool whole = offset == 0 && bytes == target.size;
  memory.hostWrite(token, whole);
  for (uint32_t index = 0; index < bytes; index += pattern.size())
    std::memcpy(target.at(offset + index), pattern.data(), pattern.size());
  if (whole && pattern.size() <= sizeof(uint32_t)) {
    uint32_t repeated = 0;
    for (size_t byte = 0; byte < sizeof(repeated); ++byte)
      repeated |= uint32_t(pattern[byte % pattern.size()]) << (byte * 8);
    memory.setPadWord(token, repeated);
  }
  return 0;
}

bool Device::hasArguments(uint32_t kernel, uint32_t count) const {
  auto found = kernels.find(kernel);
  return found != kernels.end() && count == found->second.args.size();
}

int32_t Device::dispatch(uint32_t id, const std::vector<uint32_t> &args) {
  const auto &kernel = kernels.at(id);
  std::vector<uint32_t> inputs;
  std::vector<uint8_t> scalars;
  uint32_t output = 0;
  for (size_t index = 0; index < args.size(); ++index) {
    const auto &arg = kernel.args[index];
    const uint32_t value = args[index];
    if (arg.kind == KernelArgument::Scalar) {
      for (unsigned byte = 0; byte < 4; ++byte)
        scalars.push_back(uint8_t(value >> (byte * 8)));
    } else {
      const auto requiredBytes = requiredBufferBytes(arg, args);
      if (!requiredBytes)
        return CL_INVALID_VALUE;
      auto access = BufferAccess::Read;
      if (arg.kind == KernelArgument::Output)
        access = BufferAccess::Write;
      else if (kernel.isGather)
        access = BufferAccess::GatherInput;
      try {
        buffer(value, 0, *requiredBytes, access);
      } catch (int32_t status) {
        const auto found = buffers.find(value);
        const size_t available =
            found == buffers.end() ? 0 : found->second.availableBytes(access);
        std::fprintf(
            stderr,
            "Native Device kernel %u (%s) argument %zu requires %u bytes, "
            "has %zu bytes (status %d)\n",
            id, kernel.gather.name.c_str(), index, *requiredBytes, available,
            status);
        return status;
      }
      if (arg.kind == KernelArgument::Output)
        output = value;
      else
        inputs.push_back(value);
    }
  }
  if (kernel.isGather) {
    gather->drawResident(id, inputs.data(), inputs.size(), output,
                         scalars.data(), scalars.size());
  } else {
    auto &renderer = *scalarKernels.at(id);
    renderer.bindBuffer(output, 1, 4);
    renderer.bindDescriptor(1, 1,
                            {scalars[0], scalars[1], scalars[2], scalars[3]});
    const uint32_t event = renderer.dispatch(id, 1, output);
    if (!event)
      throw std::runtime_error(renderer.lastError());
    auto &target = buffer(output, 0, 4, BufferAccess::Write);
    memory.hostWrite(output, target.size == 4);
    target.words.front() = renderer.completedBits(event);
  }
  return 0;
}

std::mutex activeMutex;
std::shared_ptr<Device> active;

std::shared_ptr<Device> current() {
  std::lock_guard lock(activeMutex);
  return active;
}

template <typename Action> int32_t submit(Action action) {
  try {
    if (auto device = current())
      return device->submit(std::move(action));
  } catch (const std::bad_alloc &) {
    return CL_OUT_OF_HOST_MEMORY;
  }
  return CL_INVALID_OPERATION;
}

bool hostRange(uint32_t offset, uint32_t bytes) {
  return offset >= 4 && bytes && uint64_t(offset) + bytes <= UINT32_MAX;
}

} // namespace

extern "C" int32_t udonclNativeDeviceOpen(const char *artifactDirectory) {
  std::lock_guard lock(activeMutex);
  if (active || !artifactDirectory)
    return CL_INVALID_OPERATION;
  try {
    active = std::make_shared<Device>(
        readDeviceArtifact(std::filesystem::u8path(artifactDirectory)));
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Native Device artifact: %s\n", error.what());
    return CL_INVALID_VALUE;
  }
}

extern "C" void udonclNativeDeviceClose(void) {
  std::shared_ptr<Device> device;
  {
    std::lock_guard lock(activeMutex);
    device = std::move(active);
  }
  if (device)
    device->stop();
}

extern "C" uint32_t udonclNativeDeviceVirtualFrames(void) {
  if (auto device = current())
    return device->virtualFrames();
  return 0;
}

extern "C" uint32_t __vrc_native_device_allocate(uint32_t, uint32_t bytes) {
  try {
    if (auto device = current())
      return device->allocate(bytes);
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Native Device allocation: %s\n", error.what());
  }
  return 0;
}

extern "C" uint32_t __vrc_native_device_sequence_scratch(uint32_t resource,
                                                         uint32_t bytes) {
  try {
    if (auto device = current())
      return device->sequenceScratch(resource, bytes);
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Native Device sequence scratch: %s\n", error.what());
  }
  return 0;
}

extern "C" int32_t __vrc_native_device_release(uint32_t token) {
  return submit([=](Device &device) { return device.release(token); });
}

extern "C" int32_t __vrc_native_device_upload(uint32_t token, uint32_t offset,
                                              uint32_t bytes,
                                              uint32_t hostOffset) {
  if (!hostRange(hostOffset, bytes))
    return CL_INVALID_VALUE;
  try {
    std::vector<uint8_t> snapshot(bytes);
    if (__vrc_native_host_read_bytes(hostOffset, snapshot.data(), bytes))
      return CL_INVALID_VALUE;
    return submit([=, snapshot = std::move(snapshot)](Device &device) {
      return device.upload(token, offset, snapshot);
    });
  } catch (const std::bad_alloc &) {
    return CL_OUT_OF_HOST_MEMORY;
  }
}

extern "C" int32_t __vrc_native_device_readback(uint32_t token, uint32_t offset,
                                                uint32_t bytes,
                                                uint32_t hostOffset) {
  if (!hostRange(hostOffset, bytes))
    return CL_INVALID_VALUE;
  return submit([=](Device &device) {
    return device.readback(token, offset, bytes, hostOffset);
  });
}

extern "C" int32_t __vrc_native_device_copy(uint32_t source,
                                            uint32_t destination, uint32_t from,
                                            uint32_t to, uint32_t bytes) {
  if (!bytes)
    return CL_INVALID_VALUE;
  return submit([=](Device &device) {
    return device.copy(source, destination, from, to, bytes);
  });
}

extern "C" int32_t __vrc_native_device_fill(uint32_t token, uint32_t offset,
                                            uint32_t bytes, uint32_t hostOffset,
                                            uint32_t patternBytes) {
  if (!hostRange(hostOffset, patternBytes) || patternBytes > 128 || !bytes ||
      (patternBytes & (patternBytes - 1)) || offset % patternBytes ||
      bytes % patternBytes)
    return CL_INVALID_VALUE;
  try {
    std::vector<uint8_t> pattern(patternBytes);
    if (__vrc_native_host_read_bytes(hostOffset, pattern.data(), patternBytes))
      return CL_INVALID_VALUE;
    return submit([=, pattern = std::move(pattern)](Device &device) {
      return device.fill(token, offset, bytes, pattern);
    });
  } catch (const std::bad_alloc &) {
    return CL_OUT_OF_HOST_MEMORY;
  }
}

extern "C" int32_t __vrc_native_device_dispatch(uint32_t kernel,
                                                const uint32_t *args,
                                                uint32_t count) {
  auto device = current();
  if (!device || !args || !device->hasArguments(kernel, count))
    return CL_INVALID_KERNEL_ARGS;
  try {
    std::vector<uint32_t> packet(args, args + count);
    return device->submit(
        [kernel, packet = std::move(packet)](Device &session) {
          return session.dispatch(kernel, packet);
        });
  } catch (const std::bad_alloc &) {
    return CL_OUT_OF_HOST_MEMORY;
  }
}

extern "C" int32_t __vrc_native_device_wait(int32_t ticket) {
  if (ticket <= 0)
    return ticket;
  if (auto device = current())
    if (auto state = device->take(ticket))
      return state->wait();
  return CL_INVALID_EVENT;
}

extern "C" void *__vrc_native_device_async(int32_t ticket) {
  if (ticket > 0) {
    if (auto device = current())
      if (auto state = device->take(ticket))
        return state->asAsync();
    ticket = CL_INVALID_EVENT;
  }
  AsyncValue *value = mlirAsyncRuntimeCreateValue(sizeof(int32_t));
  publish(value, ticket);
  return value;
}

extern "C" int32_t __vrc_native_device_flush(void) {
  return submit([](Device &) { return 0; });
}

extern "C" int32_t __vrc_native_device_checkpoint(void) {
  return submit([](Device &device) { return device.checkpoint(); });
}
