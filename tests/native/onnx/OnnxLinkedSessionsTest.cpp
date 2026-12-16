#include "ModelDeviceTest.h"
#include "OnnxReference.h"
#include "Tensor.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <array>

namespace udoncl::testing {
namespace {

class OnnxLinkedSessionsTest : public ModelDeviceTest {};

TEST_F(OnnxLinkedSessionsTest, ChainsTwoModelsAndRecreatesSession) {
  const auto source = sourceDirectory();
  const auto fixtures = source / "tests/native/onnx";
  const auto output = outputDirectory();
  auto result = Run(
      python(), {(fixtures / "linked_sessions.py").string(), output.string()});
  ASSERT_EQ(result.exitCode, 0) << result;
  const auto first = output / "first.onnx";
  const auto second = output / "second.onnx";
  std::vector<std::string> artifactOptions = {
      "--device-texel-format=rgba32_float"};
  int64_t handleCapacity = 0;
  // Link the registry with model "first" at index 1. The C Host uses names.
  for (std::string name : {"second", "first"}) {
    const auto host = output / (name + "-host.mlirbc");
    const auto metadata = output / (name + "-host.json");
    const auto staticData = output / (name + "-tensors");
    result = Run(python(),
                 {(source / "scripts/compile_onnx_mlir.py").string(),
                  (output / (name + ".onnx")).string(), "-o", host.string(),
                  "--frontend", onnxFrontend().string(), "--lower-to-host",
                  "--static-data-directory", staticData.string(),
                  "--host-metadata", metadata.string(), "--model-name", name,
                  "--device-texel-format=rgba32_float"});
    ASSERT_EQ(result.exitCode, 0) << result;
    const auto file = llvm::MemoryBuffer::getFile(metadata.string());
    ASSERT_TRUE(file) << file.getError().message();
    auto document = llvm::json::parse((*file)->getBuffer());
    if (!document)
      FAIL() << llvm::toString(document.takeError());
    const auto *object = document->getAsObject();
    ASSERT_NE(object, nullptr) << metadata;
    const auto capacity = object->getInteger("mutable_handle_capacity");
    ASSERT_TRUE(capacity && *capacity >= 0) << metadata;
    handleCapacity += *capacity;
    artifactOptions.insert(artifactOptions.end(),
                           {"--host-mlir", host.string(),
                            "--static-tensor-directory", staticData.string()});
  }

  const auto onnxRuntime = source / "libraries/udononnxruntime";
  const std::vector<std::string> onnxIncludes = {
      "-I", (onnxRuntime / "include").string()};
  const auto application = output / "app.bc";
  const auto onnxObject = output / "onnx-runtime.bc";
  const auto host = output / "host.bc";
  ASSERT_NO_FATAL_FAILURE(CompileHost(fixtures / "linked_sessions_host.c",
                                      application, onnxIncludes));
  ASSERT_NO_FATAL_FAILURE(CompileHost(onnxRuntime / "src/udononnxruntime.c",
                                      onnxObject, onnxIncludes));
  result = Run(llvmLink(), {application.string(), onnxObject.string(), "-o",
                            host.string()});
  ASSERT_EQ(result.exitCode, 0) << result;

  const auto device = output / "device.bc";
  std::vector<std::string> objects;
  for (const auto &kernel :
       {source / "libraries/udondnn/device/large_pointwise.cl",
        source / "libraries/udononnxoperators/device/reindex.cl"}) {
    const auto object = output / (kernel.stem().string() + ".bc");
    result =
        Run(clang(),
            {"-target", "spir-unknown-unknown", "-x", "cl", "-cl-std=CL1.2",
             "-cl-kernel-arg-info", "-O0", "-Xclang", "-disable-O0-optnone",
             "-fomit-frame-pointer", "-ffp-contract=off", "-emit-llvm", "-c",
             kernel.string(), "-o", object.string()});
    ASSERT_EQ(result.exitCode, 0) << result;
    objects.push_back(object.string());
  }
  objects.insert(objects.end(), {"-o", device.string()});
  result = Run(llvmLink(), objects);
  ASSERT_EQ(result.exitCode, 0) << result;
  artifactOptions.insert(artifactOptions.end(),
                         {"--device-llvm", device.string()});

  constexpr size_t words = 32;
  const std::array<int64_t, 4> shape{1, 2, 4, 4};
  const std::array<int64_t, 1> indexShape{2};
  std::vector<int64_t> indices{4, 1};
  const auto indexFile = output / "ids.i64";
  Tensor<int64_t>({2}, indices).Write(indexFile);
  std::vector<float> reference;
  std::vector<std::filesystem::path> files;
  for (float sign : {1.0f, -1.0f}) {
    std::vector<float> values(words);
    for (size_t i = 0; i < words; ++i)
      values[i] = sign * (0.25f * static_cast<float>(i) - 4.0f);
    files.push_back(output / ("x" + std::to_string(files.size()) + ".f32"));
    Tensor<float>({1, 2, 4, 4}, values).Write(files.back());
    const std::array affine{OnnxInput{"x", shape, std::span<float>(values)}};
    auto middle = runOnnxReference(first, affine);
    ASSERT_EQ(middle.size(), 1u);
    ASSERT_EQ(middle[0].name, "y");
    auto *y = std::get_if<std::vector<float>>(&middle[0].data);
    ASSERT_NE(y, nullptr);
    const std::array gather{
        OnnxInput{"a", shape, std::span<float>(*y)},
        OnnxInput{"ids", indexShape, std::span<int64_t>(indices)},
    };
    auto final = runOnnxReference(second, gather);
    ASSERT_EQ(final.size(), 2u);
    EXPECT_EQ(final[0].name, "z");
    EXPECT_EQ(final[1].name, "g");
    for (const OnnxOutput &tensor : final) {
      const auto *result = std::get_if<std::vector<float>>(&tensor.data);
      ASSERT_NE(result, nullptr);
      reference.insert(reference.end(), result->begin(), result->end());
    }
  }
  files.push_back(indexFile);
  const std::vector<size_t> outputShape{2, 38};
  const Tensor<float> expected(outputShape, std::move(reference));
  ASSERT_NO_FATAL_FAILURE(RunNativeModes(
      host, {"--base-mutable-handle-capacity", std::to_string(handleCapacity)},
      artifactOptions,
      {"-DUDONCL_AOT_ENABLE_ONNX=1", "-I", (onnxRuntime / "src").string()}, 2,
      expected.values().size(), files, 240));
  const auto sync =
      Tensor<float>::Read(output / "sync-output.f32", outputShape);
  const auto async =
      Tensor<float>::Read(output / "async-output.f32", outputShape);
  EXPECT_TRUE(ExpectNear(sync, expected, 1e-6, 0));
  EXPECT_TRUE(ExpectNear(async, expected, 1e-6, 0));
  EXPECT_TRUE(ExpectBitwiseEqual(sync, async));
}

} // namespace
} // namespace udoncl::testing
