#ifndef VRC_TESTING_NATIVEOPENCL_RUNTIME_H
#define VRC_TESTING_NATIVEOPENCL_RUNTIME_H
#include "VRC/Runtime/OpenCL/Backend.h"
#include "VRC/Testing/NativeFragment/Runtime.h"
#include <memory>
#include <unordered_map>
#include <vector>
class ResidentDevice;
class ResidentKernel;
class ResidentTexture;
namespace native_opencl {
struct GatherBinding {
  uint32_t id, words, scalarCount;
  std::string name, fragment;
  uint32_t width = 0, height = 0, inputCount = 1;
  uint32_t globalWidth = 0, globalHeight = 0;
  // Words per texel of every texture of the kernel (1: RGBA8, 4: RGBA32
  // signed-integer texels); `width` still counts words.
  uint32_t texelWords = 1;
  // Rows of every input texture (0: `height`): a kernel may read inputs
  // longer than the surface it writes. drawGather then reads
  // width * inputHeight words of every input.
  uint32_t inputHeight = 0;
  // Optional input pitches, in words, for a resident draw with a separately
  // sized output. An empty list uses the shared legacy width.
  std::vector<uint32_t> inputWidths;
  // Required logical words for each read argument, when specified by the
  // manifest. The input texture rounds each independently to whole rows.
  std::vector<uint32_t> inputWords;
};
// What resident memory moved: `uploads` and `readbacks` count whole buffers
// sent to or read from the GPU, `deviceCopies` copies between resident
// buffers and `relayouts` buffers read back because a draw needed another
// texture layout. The bytes are those of the resident textures.
struct ResidentCounters {
  uint64_t draws = 0, uploads = 0, readbacks = 0, deviceCopies = 0,
           relayouts = 0, residentBytes = 0, peakResidentBytes = 0;
};
class Session;
// Device buffers that stay on the GPU between draws: each tracked buffer
// becomes one texture when a draw needs it, the output of one draw is the
// next draw's input as it is, and the words move only when the Host
// accesses them. The caller owns each buffer's `count` words in memory and
// keeps them at `words` until forget; the GPU copy stays coherent with them:
// - hostRead before the Host reads the words: a buffer a draw wrote since is
//   read back, once;
// - hostWrite before the Host writes them: the GPU copy becomes stale and the
//   next draw that reads the buffer uploads it; unless the write covers the
//   whole buffer (`whole`), the words are first made current;
// - Session::drawResident draws by handle on the GPU and reads nothing back.
// A buffer's texture has the rows its words need (`width` words each, the
// width of the kernels that draw it): a draw that reads past the buffer's
// words reads its pad word (the word it was last filled with) to the end of
// that last row and zero texels beyond, and a draw writes only the output's
// words, as drawGather does with memory padded to the surface. Copies within
// one buffer must not overlap (as clEnqueueCopyBuffer). Every call throws on
// misuse or when the textures would exceed the device budget
// (UDONCL_NATIVE_RESIDENT_BYTES or the adapter's video memory budget).
//
// Where the renderer has no resident device (Vulkan), the memory keeps the
// same API and every draw goes through drawGather: it uploads its inputs and
// reads its target back.
class ResidentMemory {
public:
  ResidentMemory();
  ~ResidentMemory();
  ResidentMemory(const ResidentMemory &) = delete;
  ResidentMemory &operator=(const ResidentMemory &) = delete;
  bool onDevice() const { return device != nullptr; }
  // The device is a hardware adapter, not a software rasterizer (WARP).
  bool onHardware() const;
  void track(uint32_t handle, uint32_t *words, size_t count, uint32_t pad = 0);
  void forget(uint32_t handle);
  bool tracks(uint32_t handle) const { return buffers.count(handle) != 0; }
  void setPadWord(uint32_t handle, uint32_t pad);
  void hostRead(uint32_t handle);
  void hostWrite(uint32_t handle, bool whole);
  // Copies `words` words between tracked buffers: on the GPU when the
  // source's latest words are there and the destination can take them in
  // the same layout, otherwise in memory.
  void copy(uint32_t source, uint32_t destination, size_t sourceWord,
            size_t destinationWord, size_t words);
  ResidentCounters counters() const { return counts; }

private:
  friend class Session;
  struct Tracked;
  Tracked &tracked(uint32_t handle);
  void makeCurrent(Tracked &);
  void ensureTexture(Tracked &, uint32_t width, bool exact,
                     uint32_t texelWords);
  std::unique_ptr<ResidentDevice> device;
  std::unordered_map<uint32_t, std::unique_ptr<Tracked>> buffers;
  ResidentCounters counts;
};
class Session {
public:
  Session(native_test::KernelBinding binding, const std::string &source,
          const std::string &kernel, const std::string &fragment,
          const std::string &vertex);
  Session(const std::string &source, std::vector<GatherBinding> kernels,
          const std::string &vertex, ResidentMemory *memory = nullptr);
  ~Session();
  Session(const Session &) = delete;
  Session &operator=(const Session &) = delete;
  std::string deviceName() const;
  uint32_t drawCount() const;
  size_t bufferLimit() const;
  bool gatherProfile(const char *, struct udoncl_cl_gather_profile *) const;
  // With `destination`, the target starts as those `bytes` instead of a
  // clear color: the texels a partial-output kernel discards keep them.
  int drawGather(uint32_t, const unsigned char *const *, size_t, size_t,
                 const unsigned char *, size_t, unsigned char *,
                 const unsigned char *destination = nullptr) noexcept;
  bool matchesSource(const char *, size_t) const;
  bool matchesKernel(const char *) const;
  int draw(uint32_t buffer, uint32_t generation, const unsigned char scalar[4],
           unsigned char output[4]) noexcept;

  // With `memory`, the session draws the buffers it tracks by handle
  // (drawResident; drawGather then fails) on its device, and it is not the
  // active session of the udoncl_cl_* entry points: any number of such
  // sessions may share the memory.
  void drawResident(uint32_t id, const uint32_t *inputs, size_t inputCount,
                    uint32_t output, const unsigned char *scalars,
                    size_t scalarBytes);

private:
  void drawInMemory(size_t binding, const uint32_t *inputs, size_t inputCount,
                    uint32_t output, const unsigned char *scalars,
                    size_t scalarBytes);
  ResidentMemory *memory = nullptr;
  std::vector<std::unique_ptr<ResidentKernel>> residentKernels;

  native_test::KernelBinding binding;
  std::unique_ptr<native_test::Runtime> runtime;
  std::vector<GatherBinding> gatherBindings;
  std::vector<std::unique_ptr<FragmentRenderer>> gatherRenderers;
  uint32_t gatherDraws = 0;
  std::string source, kernel;
};
} // namespace native_opencl
#endif
