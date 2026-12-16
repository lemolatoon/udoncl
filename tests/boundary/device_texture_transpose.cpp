#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <bit>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 9) {
    std::cerr
        << "usage: texture-transpose-runner <texel words> "
           "<transpose or mixed> <rows> <columns> <producer> <first consumer> "
           "<second consumer> <vertex>\n";
    return 2;
  }
  try {
    unsigned rows = std::stoul(argv[3]), columns = std::stoul(argv[4]);
    unsigned words = rows * columns;
    constexpr float bias = 0.5f;
    constexpr uint32_t inputId = 1, temporaryId = 2, firstId = 3, secondId = 4;
    uint32_t texel = std::string_view(argv[1]) == "4" ? 4 : 1;
    uint32_t width = (words + texel - 1) / texel * texel;
    bool transposed = std::string_view(argv[2]) == "transpose";
    auto binding = [&](uint32_t id, const char *name, const char *fragment) {
      native_opencl::GatherBinding result{id,    width, 0, name,  fragment,
                                          width, 1,     1, width, 1};
      result.texelWords = texel;
      return result;
    };
    uint32_t initial = std::bit_cast<uint32_t>(bias);
    std::vector<uint32_t> temporary(width), first(width), second(width);
    native_opencl::ResidentMemory memory;
    memory.track(inputId, &initial, 1);
    memory.track(temporaryId, temporary.data(), temporary.size());
    memory.track(firstId, first.data(), first.size());
    memory.track(secondId, second.data(), second.size());
    auto producer = binding(1, "fill_words", argv[5]);
    if (memory.onDevice())
      producer.inputWidths = {texel};
    native_opencl::Session session("",
                                   {producer,
                                    binding(2, "select_words", argv[6]),
                                    binding(3, "select_twice", argv[7])},
                                   argv[8], &memory);
    session.drawResident(1, &inputId, 1, temporaryId, nullptr, 0);
    session.drawResident(2, &temporaryId, 1, firstId, nullptr, 0);
    session.drawResident(3, &temporaryId, 1, secondId, nullptr, 0);
    memory.hostRead(firstId);
    memory.hostRead(secondId);
    memory.hostRead(temporaryId);

    for (unsigned i = 0; i < words; ++i) {
      float originalWord = static_cast<float>((i % rows) * columns + i / rows);
      float linearWord = static_cast<float>(i);
      float physicalWord = transposed ? originalWord : linearWord;
      if (temporary[i] != std::bit_cast<uint32_t>(physicalWord + bias) ||
          first[i] != std::bit_cast<uint32_t>(originalWord + bias) ||
          second[i] != std::bit_cast<uint32_t>(2 * (physicalWord + bias))) {
        std::cerr << "Incorrect texture permutation at word " << i << "\n";
        return 1;
      }
    }
    std::cout << words << " intermediate words and both consumers match on "
              << session.deviceName() << "\n";
    return 0;
  } catch (const std::exception &failure) {
    std::cerr << failure.what() << "\n";
    return 1;
  }
}
