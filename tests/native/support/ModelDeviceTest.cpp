#include "ModelDeviceTest.h"

#include <string_view>

namespace udoncl::testing {
namespace {

constexpr std::string_view modes[] = {"sync", "async"};

} // namespace

void ModelDeviceTest::CompileHost(const std::filesystem::path &source,
                                  const std::filesystem::path &object,
                                  const std::vector<std::string> &options) {
  const auto repo = sourceDirectory();
  std::vector<std::string> args = {
      "-target",
      "spir-unknown-unknown",
      "-x",
      "c",
      "-std=c11",
      "-nostdlibinc",
      "-Xclang",
      "-fdefault-calling-conv=cdecl",
      "-O1",
      "-fno-inline",
      "-fno-discard-value-names",
      "-fomit-frame-pointer",
      "-ffp-contract=off",
      "-I",
      (repo / "include").string(),
      "-I",
      (repo / "third_party/OpenCL-Headers").string()};
  args.insert(args.end(), options.begin(), options.end());
  args.insert(args.end(),
              {"-emit-llvm", "-c", source.string(), "-o", object.string()});
  const auto result = Run(clang(), args);
  ASSERT_EQ(result.exitCode, 0) << result;
}

void ModelDeviceTest::RunNativeModes(
    const std::filesystem::path &host,
    const std::vector<std::string> &planOptions,
    const std::vector<std::string> &artifactOptions,
    const std::vector<std::string> &runtimeOptions, int count,
    size_t outputWords, const std::vector<std::filesystem::path> &inputFiles,
    unsigned runtimeTimeout, const std::filesystem::path &mainSource,
    const std::filesystem::path &workingDirectory) {
  const auto directory =
      workingDirectory.empty() ? outputDirectory() : workingDirectory;
  const auto plan = directory / "host-buffer-plan.json";
  const auto capacity = directory / "udoncl_aot_capacity.h";
  std::vector<std::string> args = {"--plan-host-buffer-capacity",
                                   host.string(),
                                   "--capacity-header",
                                   capacity.string(),
                                   "-o",
                                   plan.string()};
  args.insert(args.end(), planOptions.begin(), planOptions.end());
  auto result = Run(compiler(), args);
  ASSERT_EQ(result.exitCode, 0) << result;

  const auto runtime = sourceDirectory() / "lib/Runtime/OpenCL";
  const auto opencl = directory / "opencl.bc";
  const auto memory = directory / "device-memory.bc";
  const auto runtimeObject = directory / "runtime.bc";
  std::vector<std::string> openclOptions = {"-include", capacity.string()};
  openclOptions.insert(openclOptions.end(), runtimeOptions.begin(),
                       runtimeOptions.end());
  ASSERT_NO_FATAL_FAILURE(
      CompileHost(runtime / "OpenCLAOT.c", opencl, openclOptions));
  ASSERT_NO_FATAL_FAILURE(CompileHost(runtime / "DeviceMemory.c", memory,
                                      {"-include", capacity.string()}));
  result = Run(llvmLink(), {opencl.string(), memory.string(), "-o",
                            runtimeObject.string()});
  ASSERT_EQ(result.exitCode, 0) << result;

  const auto artifact = directory / "artifact";
  args = {"--emit-linked-artifact",
          "--target=native",
          "--native-mode=all",
          "--host-llvm",
          host.string(),
          "--host-library-llvm",
          runtimeObject.string(),
          "--host-buffer-plan",
          plan.string(),
          "-o",
          artifact.string()};
  args.insert(args.end(), artifactOptions.begin(), artifactOptions.end());
  result = Run(compiler(), args);
  ASSERT_EQ(result.exitCode, 0) << result;

  const auto main =
      mainSource.empty()
          ? sourceDirectory() / "tests/native/support/fixture_main.c"
          : mainSource;
  for (const auto mode : modes) {
    SCOPED_TRACE(mode);
    const auto variant = artifact / mode;
    const auto executable = directory / (std::string(mode) + "-fixture.exe");
    result = LinkNativeHost(variant, main, executable, mode == "async");
    ASSERT_EQ(result.exitCode, 0) << result;

    const auto output = directory / (std::string(mode) + "-output.f32");
    args = {variant.string(), std::to_string(count), output.string(),
            std::to_string(outputWords)};
    for (const auto &input : inputFiles)
      args.push_back(input.string());
    result = RunNativeHost(executable, args, runtimeTimeout);
    ASSERT_EQ(result.exitCode, 0) << result;
  }
}

} // namespace udoncl::testing
