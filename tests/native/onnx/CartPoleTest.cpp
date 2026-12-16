#include "OnnxDeviceTest.h"
#include "OnnxReference.h"
#include "Tensor.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"

#include <array>
#include <cmath>
#include <cstdlib>

namespace udoncl::testing {
namespace {

namespace fs = std::filesystem;
class CartPoleTest : public OnnxDeviceTest {};

fs::path policyInput(const char *variable, const fs::path &defaultPath) {
  if (const char *value = std::getenv(variable))
    return fs::u8path(value);
  return defaultPath;
}

TEST_F(CartPoleTest, MatchesTrainedPolicy) {
  const auto source = sourceDirectory();
  const auto example = source / "examples/cartpole";
  const auto defaults = buildDirectory() / "tests/cartpole-policy";
  const auto model =
      policyInput("UDONCL_CARTPOLE_TEST_MODEL", defaults / "cartpole.onnx");
  const auto report =
      policyInput("UDONCL_CARTPOLE_TEST_REPORT", defaults / "report.json");
  const auto file = llvm::MemoryBuffer::getFile(report.string());
  ASSERT_TRUE(file) << report << ' ' << file.getError().message();
  auto document = llvm::json::parse((*file)->getBuffer());
  if (!document)
    FAIL() << llvm::toString(document.takeError());
  const auto *object = document->getAsObject();
  ASSERT_NE(object, nullptr) << report;
  const auto schema = object->getString("schema");
  ASSERT_TRUE(schema && *schema == "udoncl.cartpole-policy.v1") << report;
  const auto digest = object->getString("model_sha256");
  ASSERT_TRUE(digest) << report;
  const auto modelFile = llvm::MemoryBuffer::getFile(model.string());
  ASSERT_TRUE(modelFile) << model << ' ' << modelFile.getError().message();
  llvm::SHA256 sha256;
  sha256.update((*modelFile)->getBuffer());
  ASSERT_EQ(llvm::toHex(sha256.final(), /*LowerCase=*/true), *digest);
  const auto *cases = object->getArray("oracle_cases");
  ASSERT_NE(cases, nullptr) << report;
  ASSERT_FALSE(cases->empty()) << report;
  ASSERT_LE(cases->size(), static_cast<size_t>(INT32_MAX) / 4);

  constexpr double absoluteTolerance = 2e-6;
  constexpr double relativeTolerance = 1e-5;
  const std::array<int64_t, 2> inputShape{1, 4};
  std::vector<float> observations;
  std::vector<double> expected;
  std::vector<int64_t> actions;
  size_t ties = 0;
  for (const auto &entry : *cases) {
    SCOPED_TRACE(actions.size());
    const auto *test = entry.getAsObject();
    ASSERT_NE(test, nullptr);
    const auto *observation = test->getArray("observation");
    const auto *logits = test->getArray("logits");
    const auto action = test->getInteger("action");
    ASSERT_TRUE(observation && observation->size() == 4);
    ASSERT_TRUE(logits && logits->size() == 2);
    ASSERT_TRUE(action);
    std::vector<float> row;
    for (const auto &field : *observation) {
      const auto value = field.getAsNumber();
      ASSERT_TRUE(value && std::isfinite(static_cast<float>(*value)));
      row.push_back(static_cast<float>(*value));
    }
    observations.insert(observations.end(), row.begin(), row.end());
    const auto negative = (*logits)[0].getAsNumber();
    const auto positive = (*logits)[1].getAsNumber();
    ASSERT_TRUE(negative && positive && std::isfinite(*negative) &&
                std::isfinite(*positive));
    ASSERT_EQ(*action, *positive > *negative);
    actions.push_back(*action);
    expected.insert(expected.end(), {*negative, *positive});
    ties += *negative == *positive;

    const std::array input{
        OnnxInput{"observation", inputShape, std::span<float>(row)}};
    const auto results = runOnnxReference(model, input);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].name, "logits");
    const auto *reference = std::get_if<std::vector<float>>(&results[0].data);
    ASSERT_TRUE(reference && reference->size() == 2);
    for (size_t lane = 0; lane < reference->size(); ++lane) {
      const double want = expected[expected.size() - 2 + lane];
      EXPECT_NEAR((*reference)[lane], want,
                  absoluteTolerance + relativeTolerance * std::abs(want));
    }
  }
  ASSERT_GT(ties, 0u);

  const int count = static_cast<int>(actions.size());
  const auto input = outputDirectory() / "observations.f32";
  Tensor<float>({actions.size(), 4}, std::move(observations)).Write(input);
  ASSERT_NO_FATAL_FAILURE(RunOnnxModels(
      {{"cartpole", model}}, example / "native_case_host.c",
      {source / "libraries/udonblas/device/arena_sgemm.cl",
       source / "libraries/udondnn/device/large_pointwise.cl",
       source / "libraries/udonaten/device/arena_pointwise.cl",
       source / "libraries/udonaten/device/arena_broadcast_pointwise.cl"},
      {"-DUDONCL_CARTPOLE_CASES=" + std::to_string(count)}, count,
      expected.size(), {input}, 600, example / "native_case_driver.c"));

  const std::vector<size_t> shape{actions.size(), 2};
  const auto sync =
      Tensor<float>::Read(outputDirectory() / "sync-output.f32", shape);
  const auto async =
      Tensor<float>::Read(outputDirectory() / "async-output.f32", shape);
  EXPECT_TRUE(ExpectBitwiseEqual(sync, async));
  for (const auto *variant : {&sync, &async}) {
    const auto &actual = variant->values();
    for (size_t index = 0; index < actions.size(); ++index) {
      SCOPED_TRACE(index);
      EXPECT_EQ(actual[index * 2 + 1] > actual[index * 2], actions[index]);
      for (size_t lane = index * 2; lane < index * 2 + 2; ++lane) {
        EXPECT_TRUE(std::isfinite(actual[lane]));
        EXPECT_NEAR(actual[lane], expected[lane],
                    absoluteTolerance +
                        relativeTolerance * std::abs(expected[lane]));
      }
    }
  }
}

} // namespace
} // namespace udoncl::testing
