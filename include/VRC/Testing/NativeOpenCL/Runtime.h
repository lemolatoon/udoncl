#ifndef VRC_TESTING_NATIVEOPENCL_RUNTIME_H
#define VRC_TESTING_NATIVEOPENCL_RUNTIME_H
#include "VRC/Runtime/OpenCL/Backend.h"
#include "VRC/Testing/NativeFragment/Runtime.h"
#include <vector>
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
};
class Session {
public:
  Session(native_test::KernelBinding binding, const std::string &source,
          const std::string &kernel, const std::string &fragment,
          const std::string &vertex);
  Session(const std::string &source, std::vector<GatherBinding> kernels,
          const std::string &vertex);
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

private:
  native_test::KernelBinding binding;
  std::unique_ptr<native_test::Runtime> runtime;
  std::vector<GatherBinding> gatherBindings;
  std::vector<std::unique_ptr<FragmentRenderer>> gatherRenderers;
  uint32_t gatherDraws = 0;
  std::string source, kernel;
};
} // namespace native_opencl
#endif
