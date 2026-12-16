#include "DeviceTest.h"

#include "llvm/Support/Program.h"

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

} // namespace udoncl::testing
