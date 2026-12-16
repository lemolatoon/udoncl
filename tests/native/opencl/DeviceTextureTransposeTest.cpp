#include "DeviceTest.h"
#include "Tensor.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string_view>
#include <vector>

namespace udoncl::testing {
namespace {
namespace fs = std::filesystem;

class DeviceTextureTransposeTest : public DeviceTest {
protected:
  void Check(uint32_t rows, uint32_t columns, uint32_t texelWords,
             std::string_view variant = {}) {
    auto directory = sourceDirectory() / "tests/lit/Artifact/Inputs";
    auto input = directory / "texture-transpose.mlir";
    if (!variant.empty()) {
      auto graph = outputDirectory() / "graph.mlir";
      std::vector<std::string> arguments = {
          (directory / "texture-transpose-input.py").string(),
          std::string(variant), input.string(), graph.string()};
      if (variant == "triton") {
        const auto ttir = sourceDirectory() /
                          "tests/infrastructure/triton/layout_transpose.ttir";
        const auto lowered = outputDirectory() / "lowered.mlir";
        auto lower =
            Run(optimizer(), {ttir.string(),
                              "--vrc-lower-triton-to-gather=buffer-"
                              "sizes=2048,2048 program-grid=64,1,1",
                              "--canonicalize", "-o", lowered.string()});
        ASSERT_EQ(lower.exitCode, 0) << lower;
        arguments.push_back(lowered.string());
      }
      auto generate = Run(python(), arguments);
      ASSERT_EQ(generate.exitCode, 0) << generate;
      input = graph;
    }

    const auto linked = outputDirectory() / "linked";
    const auto finalized = outputDirectory() / "finalized";
    const auto bundle = outputDirectory() / "bundle";
    const std::string format = texelWords == 4 ? "rgba32_float" : "rgba8_unorm";
    auto link = Run(compiler(),
                    {"--emit-linked-artifact", "--host-mlir", input.string(),
                     "--device-texel-format=" + format, "-o", linked.string()});
    ASSERT_EQ(link.exitCode, 0) << link;
    auto finalize = Run(compiler(), {"--finalize-artifact",
                                     (linked / "artifact.mlir").string(), "-o",
                                     finalized.string()});
    ASSERT_EQ(finalize.exitCode, 0) << finalize;
    auto emit = Run(compiler(), {"--export-unity-artifact",
                                 (finalized / "artifact.mlir").string(), "-o",
                                 bundle.string()});
    ASSERT_EQ(emit.exitCode, 0) << emit;

    auto manifestFile =
        llvm::MemoryBuffer::getFile((bundle / "manifest.json").string());
    ASSERT_TRUE(manifestFile) << manifestFile.getError().message();
    auto manifest = llvm::json::parse((*manifestFile)->getBuffer());
    ASSERT_TRUE(manifest) << llvm::toString(manifest.takeError());
    auto *descriptor = manifest->getAsObject();
    ASSERT_NE(descriptor, nullptr);
    auto *device = descriptor->getObject("device");
    ASSERT_NE(device, nullptr);
    auto *kernels = device->getArray("kernels");
    ASSERT_NE(kernels, nullptr);

    const auto shaderResult = PrepareNativeShaders(bundle);
    ASSERT_EQ(shaderResult.exitCode, 0) << shaderResult;
    std::string vertex;
#ifndef _WIN32
    if (const auto icd = SoftwareVulkanIcd(); !icd.empty()) {
      ASSERT_EQ(setenv("VK_DRIVER_FILES", icd.c_str(), 0), 0);
      ASSERT_EQ(setenv("VK_ICD_FILENAMES", icd.c_str(), 0), 0);
    }
    vertex = (bundle / "fullscreen.spv").string();
#endif

    constexpr std::array names{"fill_words", "select_words", "select_twice"};
    constexpr uint32_t inputId = 1, temporaryId = 2, firstId = 3, secondId = 4;
    const uint32_t words = rows * columns;
    const uint32_t width = (words + texelWords - 1) / texelWords * texelWords;
    std::vector<native_opencl::GatherBinding> bindings;
    for (const auto *name : names) {
      const auto kernel = llvm::find_if(*kernels, [&](const auto &value) {
        auto *entry = value.getAsObject();
        return entry && entry->getString("name") == name;
      });
      ASSERT_NE(kernel, kernels->end()) << name;
      auto id = kernel->getAsObject()->getInteger("id");
      ASSERT_TRUE(id) << name;
      auto shader =
          bundle / "kernels" / ("kernel_" + std::to_string(*id) + ".hlsl");
#ifndef _WIN32
      shader.replace_extension(".spv");
#endif
      auto &binding = bindings.emplace_back(
          native_opencl::GatherBinding{uint32_t(*id), words, 0, name,
                                       shader.string(), width, 1, 1, words, 1});
      binding.texelWords = texelWords;
    }
    bindings.front().inputWidths = {texelWords};
    bindings.front().inputWords = {1};

    constexpr float bias = 0.5f;
    constexpr uint32_t sentinel = 0x40e00000u;
    uint32_t biasWord = std::bit_cast<uint32_t>(bias);
    std::vector<uint32_t> temporary(width, sentinel), first(width, sentinel),
        second(width, sentinel);
    native_opencl::ResidentMemory memory;
    memory.track(inputId, &biasWord, 1);
    memory.track(temporaryId, temporary.data(), temporary.size());
    memory.track(firstId, first.data(), first.size());
    memory.track(secondId, second.data(), second.size());
    std::array ids{bindings[0].id, bindings[1].id, bindings[2].id};
    native_opencl::Session session("", std::move(bindings), vertex, &memory);
    session.drawResident(ids[0], &inputId, 1, temporaryId, nullptr, 0);
    session.drawResident(ids[1], &temporaryId, 1, firstId, nullptr, 0);
    session.drawResident(ids[2], &temporaryId, 1, secondId, nullptr, 0);
    memory.hostRead(temporaryId);
    memory.hostRead(firstId);
    memory.hostRead(secondId);

    std::vector<uint32_t> expectedTemporary(width, sentinel),
        expectedFirst(width, sentinel), expectedSecond(width, sentinel);
    for (uint32_t i = 0; i < words; ++i) {
      auto transposedWord = static_cast<float>((i % rows) * columns + i / rows);
      auto physicalWord = variant == "mixed" ? float(i) : transposedWord;
      expectedTemporary[i] = std::bit_cast<uint32_t>(physicalWord + bias);
      expectedFirst[i] = std::bit_cast<uint32_t>(transposedWord + bias);
      expectedSecond[i] = std::bit_cast<uint32_t>(2 * (physicalWord + bias));
    }
    SCOPED_TRACE(session.deviceName());
    ExpectExact(Tensor<uint32_t>({width}, temporary),
                Tensor<uint32_t>({width}, expectedTemporary));
    ExpectExact(Tensor<uint32_t>({width}, first),
                Tensor<uint32_t>({width}, expectedFirst));
    ExpectExact(Tensor<uint32_t>({width}, second),
                Tensor<uint32_t>({width}, expectedSecond));
  }
};

TEST_F(DeviceTextureTransposeTest, ClosedRgba8) { Check(32, 64, 1); }
TEST_F(DeviceTextureTransposeTest, ClosedRgba32) { Check(32, 64, 4); }
TEST_F(DeviceTextureTransposeTest, MixedRgba8) { Check(32, 64, 1, "mixed"); }
TEST_F(DeviceTextureTransposeTest, MixedRgba32) { Check(32, 64, 4, "mixed"); }
TEST_F(DeviceTextureTransposeTest, OddMatrixPreservesPackedTail) {
  Check(31, 67, 4, "odd");
}
TEST_F(DeviceTextureTransposeTest, TritonAndSynthesizedConsumersAgree) {
  Check(32, 64, 4, "triton");
}

} // namespace
} // namespace udoncl::testing
