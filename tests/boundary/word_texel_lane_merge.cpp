// Runs the lane_merge kernel of tests/infrastructure/word_texel_lane_merge,
// built with four words per RGBA32 float texel, on the native fragment renderer
// (D3D11 WARP) and compares every output word with a CPU reference. The input
// mixes the three branches of the kernel within the four lanes of each texel.
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t words = 1024, kernelId = 1;

uint32_t bits(float value) {
  uint32_t word;
  std::memcpy(&word, &value, sizeof word);
  return word;
}

/// The kernel on the CPU: values with exact sums, so the words compare
/// bit for bit.
float reference(float x) {
  uint32_t found = 0;
  if (x > 2.0f)
    found = 4;
  else if (x > 0.0f)
    found = 3;
  if (found >= 4)
    x += 2.0f;
  return x;
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: word-texel-lane-merge-runner <lane_merge fragment> "
                 "<vertex>\n";
    return 2;
  }
  try {
    native_opencl::GatherBinding binding{kernelId, words, 0, "lane_merge",
                                         argv[1],  words, 1, 1};
    binding.texelWords = 4;
    native_opencl::Session session("", {binding}, argv[2]);

    // Every texel holds one of the 3^4 patterns of the branches, with
    // different values in each branch: -1, 0 (neither), 1, 1.5 (found = 3),
    // 2.5, 3 (found = 4).
    const float choices[] = {-1.0f, 1.0f, 2.5f, 0.0f, 1.5f, 3.0f};
    std::vector<float> value(words), expected(words);
    for (uint32_t word = 0; word < words; ++word) {
      uint32_t texel = word / 4, lane = word % 4, pattern = texel;
      for (uint32_t skip = 0; skip < lane; ++skip)
        pattern /= 3;
      value[word] = choices[pattern % 3 + 3 * ((texel / 81) % 2)];
      expected[word] = reference(value[word]);
    }
    const unsigned char *inputs[] = {
        reinterpret_cast<const unsigned char *>(value.data())};
    std::vector<float> output(words, -7.0f);
    if (!session.drawGather(kernelId, inputs, 1, words * 4, nullptr, 0,
                            reinterpret_cast<unsigned char *>(output.data())))
      throw std::runtime_error("gather draw failed");
    unsigned exact = 0, divergent = 0;
    for (uint32_t word = 0; word < words; ++word) {
      exact += bits(output[word]) == bits(expected[word]);
      if (word % 4 == 0) {
        bool first = value[word] > 2.0f, mixed = false;
        for (uint32_t lane = 1; lane < 4; ++lane)
          mixed |= (value[word + lane] > 2.0f) != first;
        divergent += mixed;
      }
    }
    for (uint32_t word = 0, shown = 0; word < words && shown < 4; ++word)
      if (bits(output[word]) != bits(expected[word])) {
        std::cout << "word " << word << ": input " << value[word] << " got "
                  << output[word] << " expected " << expected[word] << "\n";
        ++shown;
      }
    std::cout << "lane_merge_bitexact=" << exact << "/" << words
              << " divergent_texels=" << divergent << "/" << words / 4
              << " draws=" << session.drawCount() << " device=\""
              << session.deviceName() << "\"\n";
    return exact == words ? 0 : 1;
  } catch (const std::exception &failure) {
    std::cerr << failure.what() << "\n";
    return 1;
  }
}
