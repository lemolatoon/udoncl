#include "OnnxDeviceTest.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

namespace udoncl::testing {

void OnnxDeviceTest::RunOnnxModels(
    const std::vector<OnnxModel> &models,
    const std::filesystem::path &hostSource,
    const std::vector<std::filesystem::path> &deviceSources,
    const std::vector<std::string> &applicationOptions, int count,
    size_t outputWords, const std::vector<std::filesystem::path> &inputFiles,
    unsigned runtimeTimeout, const std::filesystem::path &mainSource,
    const std::filesystem::path &workingDirectory) {
  const auto source = sourceDirectory();
  const auto output =
      workingDirectory.empty() ? outputDirectory() : workingDirectory;
  std::filesystem::create_directories(output);
  std::vector<std::string> artifactOptions = {
      "--device-texel-format=rgba32_float"};
  int64_t handleCapacity = 0;
  for (const auto &[name, model, frontendOptions] : models) {
    const auto host = output / (name + "-host.mlirbc");
    const auto metadata = output / (name + "-host.json");
    const auto staticData = output / (name + "-tensors");
    std::vector<std::string> frontendCommand = {
        (source / "scripts/compile_onnx_mlir.py").string(),
        model.string(),
        "-o",
        host.string(),
        "--frontend",
        onnxFrontend().string(),
        "--lower-to-host",
        "--static-data-directory",
        staticData.string(),
        "--host-metadata",
        metadata.string(),
        "--model-name",
        name,
        "--device-texel-format=rgba32_float"};
    frontendCommand.insert(frontendCommand.end(), frontendOptions.begin(),
                           frontendOptions.end());
    auto result = Run(python(), frontendCommand);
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
  std::vector<std::string> hostOptions = {"-I",
                                          (onnxRuntime / "include").string()};
  hostOptions.insert(hostOptions.end(), applicationOptions.begin(),
                     applicationOptions.end());
  const auto application = output / "app.bc";
  const auto onnxObject = output / "onnx-runtime.bc";
  const auto host = output / "host.bc";
  ASSERT_NO_FATAL_FAILURE(CompileHost(hostSource, application, hostOptions));
  ASSERT_NO_FATAL_FAILURE(
      CompileHost(onnxRuntime / "src/udononnxruntime.c", onnxObject,
                  {"-I", (onnxRuntime / "include").string()}));
  auto result = Run(llvmLink(), {application.string(), onnxObject.string(),
                                 "-o", host.string()});
  ASSERT_EQ(result.exitCode, 0) << result;

  if (!deviceSources.empty()) {
    const auto device = output / "device.bc";
    std::vector<std::string> objects;
    for (const auto &kernel : deviceSources) {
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
  }

  ASSERT_NO_FATAL_FAILURE(RunNativeModes(
      host, {"--base-mutable-handle-capacity", std::to_string(handleCapacity)},
      artifactOptions,
      {"-DUDONCL_AOT_ENABLE_ONNX=1", "-I", (onnxRuntime / "src").string()},
      count, outputWords, inputFiles, runtimeTimeout, mainSource, output));
}

} // namespace udoncl::testing
