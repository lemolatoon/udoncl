#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <array>
#include <bit>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

int runInPlace(const char *fragment, const char *vertex) {
  constexpr uint32_t kernel = 1, source = 1, staging = 2;
  constexpr size_t updatedWords = 16, logicalWords = 20;
  std::array<uint32_t, logicalWords> values;
  std::array<uint32_t, updatedWords> scratch{};
  for (size_t index = 0; index < values.size(); ++index)
    values[index] = std::bit_cast<uint32_t>(static_cast<float>(index) * 0.5f);

  native_opencl::ResidentMemory memory;
  memory.track(source, values.data(), values.size());
  memory.track(staging, scratch.data(), scratch.size());
  native_opencl::GatherBinding binding{kernel,   updatedWords, 0, "increment",
                                       fragment, updatedWords, 1, 1};
  binding.inputWidths = {logicalWords};
  native_opencl::Session session("", {binding}, vertex, &memory);
  for (unsigned launch = 0; launch < 2; ++launch) {
    session.drawResident(kernel, &source, 1, staging, nullptr, 0);
    memory.copy(staging, source, 0, 0, updatedWords);
  }
  memory.hostRead(source);
  for (size_t index = 0; index < values.size(); ++index) {
    float expected = static_cast<float>(index) * 0.5f;
    if (index < updatedWords)
      expected += 2.0f;
    if (values[index] != std::bit_cast<uint32_t>(expected)) {
      std::cerr << "Incorrect in-place result at word " << index << "\n";
      return 1;
    }
  }
  std::cout << "Triton in-place: two updates and preserved tail on "
            << session.deviceName() << "\n";
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr << "usage: triton-output-runner <plus shader> <twice shader> "
                 "<vertex shader>\n";
    return 2;
  }

  try {
    if (std::string_view(argv[1]) == "--in-place")
      return runInPlace(argv[2], argv[3]);
    constexpr uint32_t words = 16;
    constexpr uint32_t plus = 1, twice = 2;
    native_opencl::Session session(
        "",
        {{plus, words, 0, "plus", argv[1], words, 1, 1},
         {twice, words, 0, "twice", argv[2], words, 1, 1}},
        argv[3]);
    std::array<float, words> input;
    for (uint32_t index = 0; index < words; ++index)
      input[index] = static_cast<int32_t>(index) * 0.5f - 3.0f;

    const unsigned char *source =
        reinterpret_cast<const unsigned char *>(input.data());
    std::array<float, words> summed, doubled;
    if (!session.drawGather(plus, &source, 1, sizeof(input), nullptr, 0,
                            reinterpret_cast<unsigned char *>(summed.data())) ||
        !session.drawGather(twice, &source, 1, sizeof(input), nullptr, 0,
                            reinterpret_cast<unsigned char *>(doubled.data())))
      throw std::runtime_error("Triton output fragment draw failed");
    for (uint32_t index = 0; index < words; ++index)
      if (summed[index] != input[index] + 1.0f ||
          doubled[index] != input[index] * 2.0f) {
        std::cerr << "Incorrect Triton results at word " << index << ": "
                  << summed[index] << " and " << doubled[index] << "\n";
        return 1;
      }
    std::cout << "Triton plus and twice: " << words
              << " correct words in each output, " << session.drawCount()
              << " native draws on " << session.deviceName() << "\n";
    return 0;
  } catch (const std::exception &failure) {
    std::cerr << failure.what() << "\n";
    return 1;
  }
}
