#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include "../NativeFragment/Renderer.h"
#include "VRC/Runtime/OpenCL/Backend.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
namespace {
native_opencl::Session *active = nullptr;
}
namespace native_opencl {
static std::vector<GatherInputShape>
gatherInputShapes(const GatherBinding &binding) {
  std::vector<GatherInputShape> result;
  for (size_t index = 0; index < binding.inputWidths.size(); ++index) {
    const uint32_t width = binding.inputWidths[index];
    const uint32_t words = binding.inputWords[index];
    result.push_back(
        {width, std::max(1u, words / width + (words % width != 0))});
  }
  return result;
}

Session::Session(native_test::KernelBinding selected, const std::string &text,
                 const std::string &entry, const std::string &fragment,
                 const std::string &vertex)
    : binding(selected), runtime(std::make_unique<native_test::Runtime>(
                             selected, fragment, vertex)),
      source(text), kernel(entry) {
  active = this;
}
Session::~Session() {
  if (active == this)
    active = nullptr;
}
bool Session::matchesSource(const char *text, size_t length) const {
  return length == source.size() && !std::memcmp(text, source.data(), length);
}
bool Session::matchesKernel(const char *name) const {
  if (kernel == name)
    return true;
  for (const auto &binding : gatherBindings)
    if (binding.name == name)
      return true;
  return false;
}
Session::Session(const std::string &text, std::vector<GatherBinding> kernels,
                 const std::string &vertex, ResidentMemory *resident)
    : memory(resident), source(text), gatherBindings(std::move(kernels)) {
  // The OpenCL AOT runtime draws through the one active session; a session
  // over resident memory is drawn by handle (drawResident) instead, so any
  // number of them coexist.
  if ((!memory && active) || gatherBindings.empty())
    throw std::runtime_error("native OpenCL session already active or empty");
  for (const auto &binding : gatherBindings) {
    uint32_t width = binding.width ? binding.width : binding.words;
    uint32_t height = binding.height ? binding.height : 1;
    uint32_t globalWidth = binding.globalWidth ? binding.globalWidth : width;
    uint32_t globalHeight =
        binding.globalHeight ? binding.globalHeight : height;
    if (!binding.id || binding.words < 1 ||
        binding.words > vrc::vrcgpu::gatherMaxWords || !binding.inputCount ||
        binding.inputCount > 13 ||
        binding.scalarCount > 15 - binding.inputCount || !width || !height ||
        uint64_t(width) * height < binding.words || !globalWidth ||
        !globalHeight || uint64_t(globalWidth) * globalHeight != binding.words)
      throw std::runtime_error("invalid gather binding");
    if (!binding.inputWidths.empty() &&
        (!memory || !binding.texelWords ||
         binding.inputWidths.size() != binding.inputCount ||
         (!memory->onDevice() &&
          binding.inputWords.size() != binding.inputCount) ||
         std::any_of(binding.inputWidths.begin(), binding.inputWidths.end(),
                     [&](uint32_t pitch) {
                       return !pitch || pitch % binding.texelWords;
                     })))
      throw std::runtime_error("invalid independent input pitches for " +
                               binding.name);
    for (const auto &other : gatherBindings)
      if (&other != &binding &&
          (other.id == binding.id || other.name == binding.name))
        throw std::runtime_error("duplicate gather binding");
  }
  for (const auto &binding : gatherBindings) {
    uint32_t width = binding.width ? binding.width : binding.words;
    uint32_t height = binding.height ? binding.height : 1;
    if (memory && memory->device)
      residentKernels.push_back(
          memory->device->kernel(binding.fragment, width, height,
                                 binding.inputCount, binding.texelWords));
    else
      gatherRenderers.push_back(createGatherRenderer(
          binding.fragment, vertex, width, height, binding.inputCount,
          binding.texelWords, binding.inputHeight, gatherInputShapes(binding)));
  }
  if (!memory)
    active = this;
}
std::string Session::deviceName() const {
  return runtime                    ? runtime->deviceName()
         : !residentKernels.empty() ? memory->device->deviceName()
                                    : gatherRenderers.front()->deviceName();
}
uint32_t Session::drawCount() const {
  return runtime ? runtime->drawCount() : gatherDraws;
}
size_t Session::bufferLimit() const {
  size_t limit = 4;
  for (const auto &binding : gatherBindings)
    limit = std::max(limit, size_t(binding.words) * 4);
  return limit;
}
bool Session::gatherProfile(const char *name,
                            struct udoncl_cl_gather_profile *profile) const {
  *profile = {};
  for (const auto &binding : gatherBindings)
    if (binding.name == name) {
      uint32_t width = binding.width ? binding.width : binding.words;
      uint32_t height = binding.height ? binding.height : 1;
      uint32_t globalWidth = binding.globalWidth ? binding.globalWidth : width;
      uint32_t globalHeight =
          binding.globalHeight ? binding.globalHeight : height;
      *profile = {binding.id,         binding.words, binding.scalarCount,
                  binding.inputCount, width,         height,
                  globalWidth,        globalHeight};
      return true;
    }
  return false;
}
int Session::drawGather(uint32_t id, const unsigned char *const *inputs,
                        size_t inputCount, size_t bytes,
                        const unsigned char *scalars, size_t scalarBytes,
                        unsigned char *output,
                        const unsigned char *destination) noexcept {
  try {
    if (!residentKernels.empty())
      return 0; // A resident session draws by handle (drawResident).
    for (size_t i = 0; i < gatherBindings.size(); ++i) {
      const auto &binding = gatherBindings[i];
      if (binding.id != id)
        continue;
      if (inputCount != binding.inputCount || bytes != binding.words * 4 ||
          scalarBytes != binding.scalarCount * 4)
        return 0;
      size_t width = binding.width ? binding.width : binding.words;
      size_t textureBytes = width * (binding.height ? binding.height : 1) * 4;
      size_t inputBytes =
          binding.inputHeight ? width * binding.inputHeight * 4 : textureBytes;
      // A taller input texture holds width * inputHeight words of every
      // input; otherwise each input supplies the written words.
      size_t copyBytes = binding.inputHeight ? inputBytes : bytes;
      const auto shapes = gatherInputShapes(binding);
      std::vector<uint8_t> packedInputs;
      for (size_t input = 0; input < inputCount; ++input) {
        if (!inputs[input])
          return 0;
        size_t capacity = inputBytes;
        size_t copy = copyBytes;
        if (!shapes.empty()) {
          capacity = size_t(shapes[input].width) * shapes[input].height * 4;
          copy = capacity;
        }
        const size_t offset = packedInputs.size();
        packedInputs.resize(offset + capacity);
        std::memcpy(packedInputs.data() + offset, inputs[input], copy);
      }
      std::vector<uint8_t> target;
      if (destination) {
        target.assign(textureBytes, 0);
        std::memcpy(target.data(), destination, bytes);
      }
      auto result = gatherRenderers[i]->drawWords(
          packedInputs, {scalars, scalarBytes}, target);
      if (result.size() < bytes)
        return 0;
      std::memcpy(output, result.data(), bytes);
      ++gatherDraws;
      return 1;
    }
  } catch (...) {
    return 0;
  }
  return 0;
}
// One tracked Device buffer: its words in memory and, once a draw needs it,
// its texture. `memoryCurrent` / `textureCurrent` say which copy holds the
// buffer's latest words (both after a sync).
struct ResidentMemory::Tracked {
  uint32_t *words;
  size_t count;
  uint32_t pad;
  bool memoryCurrent = true, textureCurrent = false;
  std::unique_ptr<ResidentTexture> texture;
};
ResidentMemory::Tracked &ResidentMemory::tracked(uint32_t handle) {
  auto found = buffers.find(handle);
  if (found == buffers.end())
    throw std::runtime_error("untracked Device buffer " +
                             std::to_string(handle));
  return *found->second;
}
ResidentMemory::ResidentMemory() : device(createResidentDevice()) {}
ResidentMemory::~ResidentMemory() = default;
bool ResidentMemory::onHardware() const { return device && device->hardware(); }
void ResidentMemory::track(uint32_t handle, uint32_t *words, size_t count,
                           uint32_t pad) {
  if (!words || !count)
    throw std::runtime_error("a resident buffer needs words");
  auto entry = std::make_unique<Tracked>();
  entry->words = words;
  entry->count = count;
  entry->pad = pad;
  buffers[handle] = std::move(entry);
}
void ResidentMemory::forget(uint32_t handle) { buffers.erase(handle); }
void ResidentMemory::setPadWord(uint32_t handle, uint32_t pad) {
  Tracked &buffer = tracked(handle);
  if (buffer.pad == pad)
    return;
  // The texture's words past the buffer hold the pad word: they change with
  // it, so the texture is uploaded again.
  makeCurrent(buffer);
  buffer.pad = pad;
  buffer.textureCurrent = false;
}
void ResidentMemory::makeCurrent(Tracked &buffer) {
  if (buffer.memoryCurrent)
    return;
  const size_t texelWords = buffer.texture->texelWords();
  if (buffer.count % texelWords == 0) {
    device->read(*buffer.texture, 0,
                 {reinterpret_cast<uint8_t *>(buffer.words), buffer.count * 4});
  } else {
    // The last physical texel may contain padding outside the Host buffer.
    const size_t fullTexels = buffer.count / texelWords;
    if (fullTexels)
      device->read(*buffer.texture, 0,
                   {reinterpret_cast<uint8_t *>(buffer.words),
                    fullTexels * texelWords * 4});
    std::vector<uint32_t> last(texelWords);
    device->read(*buffer.texture, fullTexels * texelWords,
                 {reinterpret_cast<uint8_t *>(last.data()), texelWords * 4});
    std::copy_n(last.data(), buffer.count % texelWords,
                buffer.words + fullTexels * texelWords);
  }
  buffer.memoryCurrent = true;
  ++counts.readbacks;
}
void ResidentMemory::hostRead(uint32_t handle) { makeCurrent(tracked(handle)); }
void ResidentMemory::hostWrite(uint32_t handle, bool whole) {
  Tracked &buffer = tracked(handle);
  if (!whole)
    makeCurrent(buffer);
  buffer.memoryCurrent = true;
  buffer.textureCurrent = false;
}
// The buffer's texture in the layout a draw needs, current with the buffer:
// `width` words per row; a draw that reaches only its first row (`exact`
// false) takes any texture at least `width` wide. A texture has the rows of
// the buffer's words and no more: past them it holds the pad word to the end
// of its last row, and a draw reads zero texels beyond, as the input
// textures of drawGather end with the surface.
void ResidentMemory::ensureTexture(Tracked &buffer, uint32_t width, bool exact,
                                   uint32_t texelWords) {
  auto *texture = buffer.texture.get();
  bool fits =
      texture && texture->texelWords() == texelWords &&
      (texture->width() == width || (!exact && texture->width() >= width));
  if (texture && !fits) {
    // Another layout: the words move through memory.
    if (!buffer.memoryCurrent)
      ++counts.relayouts;
    makeCurrent(buffer);
    buffer.texture.reset();
    buffer.textureCurrent = false;
  }
  uint32_t textureWidth =
      buffer.texture ? buffer.texture->width()
      : exact        ? width
              : std::max<uint32_t>(width,
                                   uint32_t(vrc::vrcgpu::gatherSurfaceExtent));
  size_t needed = (buffer.count + textureWidth - 1) / textureWidth;
  if (!buffer.texture)
    buffer.texture = device->create(textureWidth, uint32_t(needed), texelWords);
  counts.residentBytes = device->bytes();
  counts.peakResidentBytes =
      std::max(counts.peakResidentBytes, counts.residentBytes);
  if (buffer.textureCurrent)
    return;
  std::vector<uint32_t> words(size_t(textureWidth) * buffer.texture->rows(),
                              buffer.pad);
  std::copy(buffer.words, buffer.words + buffer.count, words.begin());
  device->write(
      *buffer.texture, 0,
      {reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4});
  buffer.textureCurrent = true;
  ++counts.uploads;
}
void ResidentMemory::copy(uint32_t sourceHandle, uint32_t destinationHandle,
                          size_t sourceWord, size_t destinationWord,
                          size_t words) {
  Tracked &source = tracked(sourceHandle);
  Tracked &destination = tracked(destinationHandle);
  if (sourceWord + words > source.count ||
      destinationWord + words > destination.count)
    throw std::runtime_error("Device buffer copy out of range");
  if (!words)
    return;
  // On the GPU when the source's latest words are there and the destination
  // has (or can take) a texture of the same layout; then the destination's
  // texture is its latest copy.
  ResidentTexture *from =
      source.textureCurrent ? source.texture.get() : nullptr;
  ResidentTexture *to = destination.texture.get();
  bool aligned = from && sourceWord % from->texelWords() == 0 &&
                 destinationWord % from->texelWords() == 0 &&
                 words % from->texelWords() == 0;
  bool layout = aligned && (!to || (to->width() == from->width() &&
                                    to->texelWords() == from->texelWords()));
  bool wanted =
      layout && (!source.memoryCurrent || (to && destination.textureCurrent &&
                                           !destination.memoryCurrent));
  if (wanted) {
    if (!destination.textureCurrent)
      ensureTexture(destination, from->width(), true, from->texelWords());
    // ensureTexture may have replaced `to`; the source's texture stays.
    device->copy(*source.texture, sourceWord, *destination.texture,
                 destinationWord, words);
    destination.memoryCurrent = false;
    ++counts.deviceCopies;
    return;
  }
  makeCurrent(source);
  hostWrite(destinationHandle,
            destinationWord == 0 && words >= destination.count);
  std::memmove(destination.words + destinationWord, source.words + sourceWord,
               words * 4);
}
void Session::drawInMemory(size_t index, const uint32_t *inputs,
                           size_t inputCount, uint32_t output,
                           const unsigned char *scalars, size_t scalarBytes) {
  // Without a resident device every draw goes through memory, padded with
  // each buffer's pad word to the surface it is bound to.
  const auto &binding = gatherBindings[index];
  size_t width = binding.width ? binding.width : binding.words;
  size_t inputWords =
      binding.inputHeight ? width * binding.inputHeight : size_t(binding.words);
  const auto shapes = gatherInputShapes(binding);
  std::vector<std::vector<uint32_t>> padded;
  padded.reserve(inputCount + 1);
  auto surface = [&](uint32_t handle, size_t words) {
    auto &buffer = memory->tracked(handle);
    padded.emplace_back(std::max(words, buffer.count), buffer.pad);
    std::copy(buffer.words, buffer.words + buffer.count, padded.back().begin());
    return reinterpret_cast<const unsigned char *>(padded.back().data());
  };
  std::vector<const unsigned char *> bytes;
  for (size_t input = 0; input < inputCount; ++input) {
    const size_t words =
        shapes.empty() ? inputWords
                       : size_t(shapes[input].width) * shapes[input].height;
    bytes.push_back(surface(inputs[input], words));
  }
  const unsigned char *target = surface(output, binding.words);
  std::vector<uint32_t> result(binding.words);
  if (!drawGather(binding.id, bytes.data(), bytes.size(), binding.words * 4,
                  scalars, scalarBytes,
                  reinterpret_cast<unsigned char *>(result.data()), target))
    throw std::runtime_error("draw failed for " + binding.name);
  --gatherDraws; // drawResident counts it.
  auto &out = memory->tracked(output);
  std::copy(result.begin(), result.begin() + std::min(result.size(), out.count),
            out.words);
  memory->counts.uploads += inputCount + 1;
  ++memory->counts.readbacks;
}
void Session::drawResident(uint32_t id, const uint32_t *inputs,
                           size_t inputCount, uint32_t output,
                           const unsigned char *scalars, size_t scalarBytes) {
  size_t index = 0;
  while (index < gatherBindings.size() && gatherBindings[index].id != id)
    ++index;
  if (index == gatherBindings.size())
    throw std::runtime_error("unknown gather kernel " + std::to_string(id));
  const auto &binding = gatherBindings[index];
  if (inputCount != binding.inputCount ||
      scalarBytes != binding.scalarCount * 4)
    throw std::runtime_error("wrong arguments for " + binding.name);
  if (!memory)
    throw std::runtime_error("drawResident needs resident memory");
  if (residentKernels.empty()) {
    drawInMemory(index, inputs, inputCount, output, scalars, scalarBytes);
  } else {
    uint32_t width = binding.width ? binding.width : binding.words;
    uint32_t height = binding.height ? binding.height : 1;
    uint32_t inputRows = binding.inputHeight ? binding.inputHeight : height;
    // A draw over more than one row needs textures of its width.
    bool exact = height > 1 || inputRows > 1;
    bool separateInputs = !binding.inputWidths.empty();
    for (size_t input = 0; input < inputCount; ++input) {
      uint32_t inputWidth = separateInputs ? binding.inputWidths[input] : width;
      memory->ensureTexture(memory->tracked(inputs[input]), inputWidth,
                            exact || separateInputs, binding.texelWords);
    }
    memory->ensureTexture(memory->tracked(output), width,
                          exact || separateInputs, binding.texelWords);
    std::vector<ResidentTexture *> textures;
    for (size_t input = 0; input < inputCount; ++input)
      textures.push_back(memory->tracked(inputs[input]).texture.get());
    auto &out = memory->tracked(output);
    // The draw covers its whole surface; the words it must not change (past
    // its words or past the output's, which hold the pad word) are kept
    // aside and put back.
    size_t surface =
        std::min<size_t>(size_t(width) * height,
                         size_t(out.texture->width()) * out.texture->rows());
    uint32_t texel = binding.texelWords;
    const size_t outputEnd = std::min<size_t>(binding.words, out.count);
    size_t keepFrom = outputEnd;
    const size_t partialWords = outputEnd % texel;
    const size_t partialStart = outputEnd - partialWords;
    std::vector<uint8_t> keptTexel;
    if (keepFrom < surface && partialWords) {
      // Preserve the other channels of a texel shared by the written prefix
      // and the untouched tail. Only whole texels can be copied on the GPU.
      keptTexel.resize(texel * 4);
      memory->device->read(*out.texture, partialStart, keptTexel);
      keepFrom = partialStart + texel;
    }
    std::unique_ptr<ResidentTexture> kept;
    size_t keptAt = 0;
    if (keepFrom < surface) {
      // Only the rows that hold those words.
      uint32_t textureWidth = out.texture->width();
      size_t firstRow = keepFrom / textureWidth;
      size_t lastRow = (surface - 1) / textureWidth;
      keptAt = keepFrom - firstRow * textureWidth;
      kept = memory->device->create(textureWidth,
                                    uint32_t(lastRow - firstRow + 1), texel);
      memory->device->copy(*out.texture, keepFrom, *kept, keptAt,
                           surface - keepFrom);
    }
    memory->device->draw(*residentKernels[index], textures, *out.texture,
                         {scalars, scalarBytes});
    if (!keptTexel.empty()) {
      std::vector<uint8_t> writtenTexel(keptTexel.size());
      memory->device->read(*out.texture, partialStart, writtenTexel);
      std::copy_n(writtenTexel.begin(), partialWords * 4, keptTexel.begin());
      memory->device->write(*out.texture, partialStart, keptTexel);
    }
    if (kept)
      memory->device->copy(*kept, keptAt, *out.texture, keepFrom,
                           surface - keepFrom);
    out.memoryCurrent = false;
    out.textureCurrent = true;
  }
  ++gatherDraws;
  ++memory->counts.draws;
  memory->counts.residentBytes = memory->device ? memory->device->bytes() : 0;
}
int Session::draw(uint32_t buffer, uint32_t generation,
                  const unsigned char bytes[4],
                  unsigned char output[4]) noexcept {
  try {
    if (!runtime)
      return 0;
    runtime->bindBuffer(buffer, generation, 4);
    runtime->bindDescriptor(1, generation,
                            {bytes[0], bytes[1], bytes[2], bytes[3]});
    auto event = runtime->dispatch(binding.id, 1, buffer);
    if (!event)
      return 0;
    auto word = runtime->completedBits(event);
    for (unsigned i = 0; i < 4; i++)
      output[i] = static_cast<unsigned char>(word >> (8 * i));
    return 1;
  } catch (...) {
    return 0;
  }
}
} // namespace native_opencl
extern "C" int udoncl_cl_source_matches(const char *text, size_t length) {
  return active && active->matchesSource(text, length);
}
extern "C" int udoncl_cl_kernel_matches(const char *name) {
  return active && active->matchesKernel(name);
}
extern "C" int udoncl_cl_draw(uint32_t buffer, uint32_t generation,
                              const unsigned char scalar[4],
                              unsigned char result[4]) {
  return active ? active->draw(buffer, generation, scalar, result) : 0;
}

extern "C" size_t udoncl_cl_buffer_limit(void) {
  return active ? active->bufferLimit() : 4;
}
extern "C" int
udoncl_cl_gather_profile(const char *name,
                         struct udoncl_cl_gather_profile *profile) {
  *profile = {};
  return active && active->gatherProfile(name, profile);
}
extern "C" int udoncl_cl_draw_gather(uint32_t id,
                                     const unsigned char *const *inputs,
                                     size_t inputCount, size_t bytes,
                                     const unsigned char *scalars,
                                     size_t scalarBytes,
                                     unsigned char *output) {
  return active ? active->drawGather(id, inputs, inputCount, bytes, scalars,
                                     scalarBytes, output)
                : 0;
}
