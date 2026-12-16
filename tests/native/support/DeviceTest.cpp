#include "DeviceTest.h"

#include "llvm/Support/Program.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <optional>
#include <sstream>
#include <string_view>
#include <utility>

namespace udoncl::testing {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t defaultSeed = 0x55444F4E434C;

bool isPathComponent(std::string_view value) {
  return !value.empty() &&
         value.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                 "abcdefghijklmnopqrstuvwxyz_") ==
             std::string_view::npos;
}

std::string readLog(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

} // namespace

std::ostream &operator<<(std::ostream &stream, const ProcessResult &result) {
  return stream << result.command << "\nExit code: " << result.exitCode
                << "\nLaunch error: " << result.launchError << "\nStdout:\n"
                << result.output << "\nStderr:\n"
                << result.error;
}

void DeviceTest::SetUp() {
  const ::testing::TestInfo *test =
      ::testing::UnitTest::GetInstance()->current_test_info();
  ASSERT_TRUE(isPathComponent(test->test_suite_name()));
  ASSERT_TRUE(isPathComponent(test->name()));

  std::error_code error;
  const fs::path resolvedBuild = fs::canonical(buildDirectory(), error);
  ASSERT_FALSE(error) << buildDirectory() << ": " << error.message();
  outputPath =
      resolvedBuild / "test-output" / test->test_suite_name() / test->name();
  const fs::path resolvedOutput = fs::weakly_canonical(outputPath, error);
  ASSERT_FALSE(error) << outputPath << ": " << error.message();
  ASSERT_EQ(resolvedOutput, outputPath) << "Redirected case output directory";
  fs::remove_all(outputPath, error);
  ASSERT_FALSE(error) << outputPath << ": " << error.message();
  fs::create_directories(outputPath, error);
  ASSERT_FALSE(error) << outputPath << ": " << error.message();

  inputSeed = defaultSeed;
  if (const char *overrideValue = std::getenv("UDONCL_NATIVE_TEST_SEED")) {
    const std::string_view text(overrideValue);
    const char *end = text.data() + text.size();
    const auto [next, status] = std::from_chars(text.data(), end, inputSeed);
    ASSERT_TRUE(status == std::errc{} && next == end)
        << "UDONCL_NATIVE_TEST_SEED must be an unsigned 64-bit decimal value";
  }
  generator.seed(inputSeed);
  RecordProperty("seed", std::to_string(inputSeed));
}

fs::path DeviceTest::sourceDirectory() {
  return fs::u8path(UDONCL_TEST_SOURCE_DIR);
}

fs::path DeviceTest::buildDirectory() {
  return fs::u8path(UDONCL_TEST_BUILD_DIR);
}

fs::path DeviceTest::compiler() { return fs::u8path(UDONCL_TEST_COMPILER); }

fs::path DeviceTest::optimizer() { return fs::u8path(UDONCL_TEST_OPTIMIZER); }

fs::path DeviceTest::translator() { return fs::u8path(UDONCL_TEST_TRANSLATOR); }

fs::path DeviceTest::onnxFrontend() {
  return fs::u8path(UDONCL_TEST_ONNX_FRONTEND);
}

fs::path DeviceTest::clang() { return fs::u8path(UDONCL_TEST_CLANG); }

fs::path DeviceTest::llvmLink() { return fs::u8path(UDONCL_TEST_LLVM_LINK); }

fs::path DeviceTest::python() { return fs::u8path(UDONCL_TEST_PYTHON); }

ProcessResult DeviceTest::Run(const fs::path &executable,
                              const std::vector<std::string> &arguments,
                              unsigned timeoutSeconds,
                              const std::vector<std::string> &environment) {
  std::vector<std::string> command;
  if (!environment.empty()) {
    command = {UDONCL_TEST_CMAKE, "-E", "env"};
    command.insert(command.end(), environment.begin(), environment.end());
    command.push_back("--");
  }
  command.push_back(executable.u8string());
  command.insert(command.end(), arguments.begin(), arguments.end());
  const std::vector<llvm::StringRef> argumentRefs(command.begin(),
                                                  command.end());
  std::ostringstream printableCommand;
  const char *separator = "";
  for (const std::string &argument : command) {
    printableCommand << separator << std::quoted(argument);
    separator = " ";
  }

  const std::string logPrefix = "process-" + std::to_string(++processNumber);
  const fs::path stdoutPath = outputPath / (logPrefix + ".stdout.log");
  const fs::path stderrPath = outputPath / (logPrefix + ".stderr.log");
  const std::string stdoutName = stdoutPath.u8string();
  const std::string stderrName = stderrPath.u8string();
  const std::array<std::optional<llvm::StringRef>, 3> redirects = {
      llvm::StringRef(""), stdoutName, stderrName};
  std::string launchError;
  const int exitCode =
      llvm::sys::ExecuteAndWait(command.front(), argumentRefs, std::nullopt,
                                redirects, timeoutSeconds, 0, &launchError);
  return {exitCode, printableCommand.str(), readLog(stdoutPath),
          readLog(stderrPath), std::move(launchError)};
}

ProcessResult DeviceTest::CompileDeviceOpenCL(const fs::path &source,
                                              const fs::path &object) {
  return Run(clang(),
             {"-target", "spir-unknown-unknown", "-x", "cl", "-cl-std=CL1.2",
              "-cl-kernel-arg-info", "-O0", "-Xclang", "-disable-O0-optnone",
              "-fomit-frame-pointer", "-ffp-contract=off", "-emit-llvm", "-c",
              source.u8string(), "-o", object.u8string()});
}

ProcessResult
DeviceTest::PrepareNativeShaders(const fs::path &artifactDirectory) {
#ifndef _WIN32
  const fs::path shaders = artifactDirectory / "kernels";
  if (fs::is_directory(shaders)) {
    auto glslang = llvm::sys::findProgramByName("glslangValidator");
    if (!glslang)
      return {-1, "glslangValidator", "", "", glslang.getError().message()};
    const auto compileShader = [&](const fs::path &input, const char *stage) {
      fs::path output = input;
      output.replace_extension(".spv");
      return Run(fs::u8path(*glslang),
                 {"-D", "-V", "-S", stage, "-e", stage, "--auto-map-bindings",
                  "--auto-map-locations", input.u8string(), "-o",
                  output.u8string()});
    };
    const fs::path vertex = artifactDirectory / "fullscreen.hlsl";
    std::ofstream(vertex)
        << "float4 vert(uint id : SV_VertexID) : SV_Position {\n"
           "  return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, "
           "1);\n"
           "}\n";
    auto vertexResult = compileShader(vertex, "vert");
    if (vertexResult.exitCode)
      return vertexResult;
    std::vector<fs::path> fragments;
    for (const auto &shader : fs::directory_iterator(shaders))
      if (shader.path().extension() == ".hlsl")
        fragments.push_back(shader.path());
    std::sort(fragments.begin(), fragments.end());
    for (const auto &fragment : fragments) {
      auto result = compileShader(fragment, "frag");
      if (result.exitCode)
        return result;
    }
  }
#endif
  return {};
}

ProcessResult DeviceTest::LinkNativeHost(const fs::path &artifactDirectory,
                                         const fs::path &mainSource,
                                         const fs::path &executable,
                                         bool asyncRuntime) {
  auto shaders = PrepareNativeShaders(artifactDirectory);
  if (shaders.exitCode)
    return shaders;
  fs::path mainObject = executable;
  mainObject.replace_extension(".o");
  std::vector<std::string> compile = {
      "-std=c11",
      "-c",
      mainSource.u8string(),
      "-I" + (sourceDirectory() / "lib/Runtime/NativeHost").u8string(),
      "-I" + (sourceDirectory() / "include").u8string(),
      "-o",
      mainObject.u8string()};
#ifdef _WIN32
  compile.emplace_back("-fms-runtime-lib=dll");
#endif
  auto mainResult = Run(clang(), compile);
  if (mainResult.exitCode)
    return mainResult;
  std::vector<std::string> link = {"--driver-mode=g++",
                                   mainObject.u8string(),
                                   (artifactDirectory / "host.bc").u8string(),
                                   UDONCL_TEST_NATIVE_LINK_LIBRARY,
                                   "-o",
                                   executable.u8string()};
  if (asyncRuntime)
    link.emplace_back(UDONCL_TEST_ASYNC_LINK_LIBRARY);
  const auto runtime = fs::u8path(UDONCL_TEST_NATIVE_RUNTIME);
  const auto async = fs::u8path(UDONCL_TEST_ASYNC_RUNTIME);
#ifdef _WIN32
  link.emplace_back("-fms-runtime-lib=dll");
  for (const auto &library : {runtime, async})
    fs::copy_file(library, executable.parent_path() / library.filename(),
                  fs::copy_options::overwrite_existing);
#else
  link.emplace_back("-Wl,-rpath," + runtime.parent_path().u8string());
  link.emplace_back("-Wl,-rpath," + async.parent_path().u8string());
#endif
  return Run(clang(), link);
}

fs::path DeviceTest::SoftwareVulkanIcd() {
#ifndef _WIN32
  if (!std::getenv("VK_DRIVER_FILES") && !std::getenv("VK_ICD_FILENAMES")) {
    const fs::path icds("/usr/share/vulkan/icd.d");
    if (fs::is_directory(icds)) {
      for (const auto &entry : fs::directory_iterator(icds)) {
        const auto name = entry.path().filename().u8string();
        if (name.rfind("lvp_icd", 0) == 0 &&
            entry.path().extension() == ".json") {
          return entry.path();
        }
      }
    }
  }
#endif
  return {};
}

ProcessResult DeviceTest::RunNativeHost(const fs::path &executable,
                                        const std::vector<std::string> &args,
                                        unsigned timeoutSeconds,
                                        std::vector<std::string> environment) {
  if (!std::getenv("UDONCL_NATIVE_SHADER_CACHE"))
    environment.push_back("UDONCL_NATIVE_SHADER_CACHE=" +
                          (outputDirectory() / "shader-cache").u8string());
  if (const auto icd = SoftwareVulkanIcd(); !icd.empty()) {
    environment.push_back("VK_DRIVER_FILES=" + icd.u8string());
    environment.push_back("VK_ICD_FILENAMES=" + icd.u8string());
  }
  return Run(executable, args, timeoutSeconds, environment);
}

} // namespace udoncl::testing
