#include "DeviceTest.h"
#include "Tensor.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace udoncl::testing {
namespace {

std::string toolPath(const std::filesystem::path &path) {
  const auto utf8 = path.u8string();
  return {utf8.begin(), utf8.end()};
}

class DeviceWordTest : public DeviceTest {
protected:
  void CopyWords(const char *element, const char *format, uint32_t texelWords) {
    constexpr uint32_t width = 8192, height = 16, count = width * height;
    const auto source = outputDirectory() / "copy.cl";
    std::ofstream(source) << "__kernel void copy_words(__global const "
                          << element << " *input, __global " << element
                          << " *output) {\n"
                             "  uint index = (uint)get_global_id(1) * 8192u + "
                             "(uint)get_global_id(0);\n"
                             "  output[index] = input[index];\n"
                             "}\n";
    const auto inputs = WordPatterns(count);
    CheckWords(source, "copy_words", format, texelWords, width, height, inputs,
               inputs);
  }

  void CheckDivergentLanes() {
    constexpr uint32_t width = 1024;
    constexpr float choices[] = {-1.0f, 1.0f, 2.5f, 0.0f, 1.5f, 3.0f};
    std::vector<float> inputs(width), expected(width);
    // Visit all 3^4 patterns of branch choices within a four-word texel.
    for (uint32_t texel = 0; texel < width / 4; ++texel) {
      uint32_t pattern = texel % 81;
      for (uint32_t lane = 0; lane < 4; ++lane) {
        const auto index = texel * 4 + lane;
        const float value = choices[pattern % 3 + 3 * ((texel / 81) % 2)];
        inputs[index] = value;
        expected[index] = value > 2.0f ? value + 2.0f : value;
        pattern /= 3;
      }
    }
    const auto source =
        sourceDirectory() / "tests/native/opencl/word_texel_lane_merge.cl";
    CheckWords(source, "lane_merge", "rgba32_float", 4, width, 1, inputs,
               expected);
  }

private:
  template <typename Word>
  void CheckWords(const std::filesystem::path &source, const char *entry,
                  const char *format, uint32_t texelWords, uint32_t width,
                  uint32_t height, const std::vector<Word> &inputs,
                  const std::vector<Word> &expected) {
    static_assert(sizeof(Word) == sizeof(uint32_t));
    const uint32_t count = width * height;
    const auto object = outputDirectory() / "copy.bc";
    auto result =
        Run(clang(),
            {"-target", "spir-unknown-unknown", "-x", "cl", "-cl-std=CL1.2",
             "-cl-kernel-arg-info", "-O0", "-Xclang", "-disable-O0-optnone",
             "-fomit-frame-pointer", "-ffp-contract=off", "-emit-llvm", "-c",
             toolPath(source), "-o", toolPath(object)});
    ASSERT_EQ(result.exitCode, 0) << result;
    const auto config = outputDirectory() / "device.json";
    std::ofstream(config)
        << "{\"schema_version\":1,\"profile\":\"gather-f32\","
           "\"kernel\":\""
        << entry
        << "\",\"kernel_id\":1,"
           "\"words\":"
        << count << ",\"global_size\":[" << width << "," << height
        << ",1],\"local_size\":[1,1,1],\"global_offset\":[0,0,0],"
           "\"texel_format\":\""
        << format << "\"}";
    const auto artifact = outputDirectory() / "artifact";
    result = Run(compiler(),
                 {"--emit-native-device-bundle", toolPath(config),
                  "--device-llvm", toolPath(object), "-o", toolPath(artifact)});
    ASSERT_EQ(result.exitCode, 0) << result;
    result = PrepareNativeShaders(artifact);
    ASSERT_EQ(result.exitCode, 0) << result;
    auto fragment = artifact / "kernels/kernel_1.hlsl";
    std::string vertex;
#ifndef _WIN32
    fragment.replace_extension(".spv");
    vertex = toolPath(artifact / "fullscreen.spv");
    if (const auto icd = SoftwareVulkanIcd(); !icd.empty()) {
      ASSERT_EQ(setenv("VK_DRIVER_FILES", icd.c_str(), 0), 0);
      ASSERT_EQ(setenv("VK_ICD_FILENAMES", icd.c_str(), 0), 0);
    }
#endif
    native_opencl::GatherBinding binding{
        1, count, 0, entry, toolPath(fragment), width, height, 1};
    binding.texelWords = texelWords;
    native_opencl::Session session("", {binding}, vertex);
    const auto *input = reinterpret_cast<const unsigned char *>(inputs.data());
    std::vector<Word> outputs(count);
    ASSERT_TRUE(
        session.drawGather(1, &input, 1, count * sizeof(uint32_t), nullptr, 0,
                           reinterpret_cast<unsigned char *>(outputs.data())));
    EXPECT_TRUE(
        ExpectBitwiseEqual(Tensor<Word>({height, width}, std::move(outputs)),
                           Tensor<Word>({height, width}, expected)));
  }
  std::vector<uint32_t> WordPatterns(uint32_t count) {
    std::vector<uint32_t> words;
    // Exercise every byte value in every lane, including sign boundaries.
    for (unsigned lane = 0; lane < 32; lane += 8)
      for (uint32_t byte = 0; byte < 256; ++byte)
        for (uint32_t fill : {0x00u, 0xffu, 0x80u, 0x7fu}) {
          const uint32_t rest = fill * 0x01010101u & ~(0xffu << lane);
          words.push_back(rest | (byte << lane));
        }
    for (uint32_t low = 0; low < 256; low += 5)
      for (uint32_t high = 0; high < 256; high += 3) {
        words.push_back(low | (high << 8));
        words.push_back((low << 16) | (high << 24));
        words.push_back(low | (high << 8) | 0xffff0000u);
      }
    // The float shader must preserve NaN payloads, signed zeros and subnormals.
    for (uint32_t special :
         {0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u,
          0xffc00000u, 0x7f800001u, 0x7fbfffffu, 0xffffffffu, 0x00000001u,
          0x807fffffu, 0x00800000u, 0x7f7fffffu, 0xfffffffeu, 0x0000ffffu,
          0xffff0000u, 0x00ff00ffu, 0xff00ff00u, 0x3f800000u, 0xbf800000u})
      words.push_back(special);
    while (words.size() < count)
      words.push_back(static_cast<uint32_t>(random()()));
    return words;
  }
};

TEST_F(DeviceWordTest, PreservesUintBitsInByteTexels) {
  CopyWords("uint", "rgba8_unorm", 1);
}

TEST_F(DeviceWordTest, PreservesFloatBitsInByteTexels) {
  CopyWords("float", "rgba8_unorm", 1);
}

TEST_F(DeviceWordTest, PreservesUintBitsInFloatTexels) {
#ifdef _WIN32
  CopyWords("uint", "rgba32_float", 4);
#else
  GTEST_SKIP() << "This renderer does not support four-word texels";
#endif
}

TEST_F(DeviceWordTest, PreservesFloatBitsInFloatTexels) {
#ifdef _WIN32
  CopyWords("float", "rgba32_float", 4);
#else
  GTEST_SKIP() << "This renderer does not support four-word texels";
#endif
}

TEST_F(DeviceWordTest, KeepsDivergentBranchesIndependentInFourWordTexels) {
#ifdef _WIN32
  CheckDivergentLanes();
#else
  GTEST_SKIP() << "This renderer does not support four-word texels";
#endif
}

} // namespace
} // namespace udoncl::testing
