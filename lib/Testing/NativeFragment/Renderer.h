#ifndef UDONCL_NATIVE_TEST_RENDERER_H
#define UDONCL_NATIVE_TEST_RENDERER_H
#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>
// Actual offscreen graphics rendering. This API is only a native test adapter;
// it is not the Udon/VRChat runtime, a VM, or an interpreter for Device IR.
class FragmentRenderer {
public:
  virtual ~FragmentRenderer() = default;
  virtual std::array<uint8_t, 4> draw(float uniform) = 0;
  // With `destination` (a gather draw's target words), the target starts
  // with those words instead of a clear color, so a fragment that discards
  // keeps its texel as it was.
  virtual std::vector<uint8_t>
  drawWords(std::span<const uint8_t> input, std::span<const uint8_t> scalars,
            std::span<const uint8_t> destination = {}) = 0;
  virtual std::string deviceName() const = 0;
};
std::unique_ptr<FragmentRenderer>
createFragmentRenderer(const std::string &shader, const std::string &vertex);
struct GatherInputShape {
  uint32_t width, height;
};
// `width` counts words; with `texelWords` 4 every texture is
// R32G32B32A32_FLOAT with width / 4 texels per row (the same bytes). The
// input textures have `inputHeight` rows (0: the target's `height`), so a
// kernel may read inputs longer than the surface it writes; drawWords then
// takes width * inputHeight words per input.
std::unique_ptr<FragmentRenderer>
createGatherRenderer(const std::string &shader, const std::string &vertex,
                     uint32_t width, uint32_t height = 1,
                     uint32_t inputCount = 1, uint32_t texelWords = 1,
                     uint32_t inputHeight = 0,
                     const std::vector<GatherInputShape> &inputShapes = {});
// GPU-resident Device memory of a native session: one texture per Device
// buffer that stays on the GPU between draws, so the output of one draw is
// the next draw's input without a readback. A texture holds `rows` rows of
// `width` words (`texelWords` words per texel, as the gather renderer's),
// word i at texel (i % width, i / width). Word ranges are texel aligned.
class ResidentTexture {
public:
  virtual ~ResidentTexture() = default;
  virtual uint32_t width() const = 0;
  virtual uint32_t rows() const = 0;
  virtual uint32_t texelWords() const = 0;
};
class ResidentKernel {
public:
  virtual ~ResidentKernel() = default;
};
class ResidentDevice {
public:
  virtual ~ResidentDevice() = default;
  virtual std::string deviceName() const = 0;
  // A hardware adapter rather than a software rasterizer (WARP).
  virtual bool hardware() const = 0;
  // Bytes of the resident textures; creating one past `budget()` throws.
  virtual uint64_t bytes() const = 0;
  virtual uint64_t budget() const = 0;
  virtual std::unique_ptr<ResidentTexture> create(uint32_t width, uint32_t rows,
                                                  uint32_t texelWords) = 0;
  virtual void write(ResidentTexture &, size_t firstWord,
                     std::span<const uint8_t> bytes) = 0;
  virtual void read(ResidentTexture &, size_t firstWord,
                    std::span<uint8_t> bytes) = 0;
  // Copies words between textures of one width and texel format (or within
  // one texture; overlapping ranges copy as if through a temporary).
  virtual void copy(ResidentTexture &source, size_t sourceWord,
                    ResidentTexture &destination, size_t destinationWord,
                    size_t words) = 0;
  // A gather kernel drawing a `width` x `height` word surface.
  virtual std::unique_ptr<ResidentKernel>
  kernel(const std::string &shader, uint32_t width, uint32_t height,
         uint32_t inputCount, uint32_t texelWords) = 0;
  // Draws into `target` as it is (a fragment that discards keeps its texel)
  // from `inputs`; an input that is the target reads its words from before
  // the draw.
  virtual void draw(ResidentKernel &, std::span<ResidentTexture *const> inputs,
                    ResidentTexture &target,
                    std::span<const uint8_t> scalars) = 0;
};
// The resident device of this platform's renderer, or null where the
// renderer has none (the Vulkan renderer): a session then keeps its Device
// buffers in memory and draws through createGatherRenderer.
// UDONCL_NATIVE_RESIDENT_BYTES, when set, is the budget in bytes; otherwise
// a hardware adapter's is its local video memory budget and WARP's is
// unlimited.
std::unique_ptr<ResidentDevice> createResidentDevice();
#endif
