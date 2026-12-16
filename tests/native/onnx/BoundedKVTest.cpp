#include "OnnxDeviceTest.h"
#include "Tensor.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

namespace udoncl::testing {
namespace {

class BoundedKVTest : public OnnxDeviceTest {};

TEST_F(BoundedKVTest, PreservesResidentCacheAcrossResetAndGrowth) {
  constexpr size_t cases = 24;
  constexpr size_t attention = 32;
  constexpr size_t outputWords = attention + 2 * 2 * 9 * 8;
  constexpr size_t denseAtBound = 6;
  constexpr uint32_t undefinedOutput = 0xffffffff;

  const auto source = sourceDirectory();
  const auto fixture = source / "tests/native/onnx";
  const auto output = outputDirectory();
  const auto model = output / "bounded-kv.onnx";
  const auto result = Run(
      python(), {(fixture / "bounded_kv_data.py").string(), output.string()});
  ASSERT_EQ(result.exitCode, 0) << result;

  const std::vector<std::string> bounded = {"--dimension",       "batch=1",
                                            "--dimension",       "sequence=1",
                                            "--dimension-bound", "past=8"};
  const std::vector<std::string> fixed = {"--dimension", "batch=1",
                                          "--dimension", "sequence=1",
                                          "--dimension", "past=8"};
  const auto libraries = source / "libraries";
  const auto deviceSources =
      std::vector{libraries / "udonblas/device/arena_sgemm.cl",
                  libraries / "udondnn/device/large_pointwise.cl",
                  libraries / "udononnxoperators/device/reindex.cl"};
  constexpr std::array casesPerVariant{8, 15, 1};
  constexpr std::array names{"bounded", "aliased", "fixed"};
  std::vector<uint32_t> sync, async;
  for (size_t variant = 0; variant < names.size(); ++variant) {
    SCOPED_TRACE(names[variant]);
    const auto directory = output / names[variant];
    const int count = casesPerVariant[variant];
    ASSERT_NO_FATAL_FAILURE(RunOnnxModels(
        {{"decoder", model, variant == 2 ? fixed : bounded}},
        fixture / "bounded_kv_host.c", deviceSources,
        {"-DKV_VARIANT=" + std::to_string(variant)}, count, count * outputWords,
        {output / "bounded-kv-input.bin"}, 240, {}, directory));
    const std::vector<size_t> shape{static_cast<size_t>(count), outputWords};
    const auto before =
        Tensor<uint32_t>::Read(directory / "sync-output.f32", shape);
    const auto after =
        Tensor<uint32_t>::Read(directory / "async-output.f32", shape);
    sync.insert(sync.end(), before.values().begin(), before.values().end());
    async.insert(async.end(), after.values().begin(), after.values().end());
  }

  const auto reference = Tensor<uint32_t>::Read(
      output / "bounded-kv-reference.bin", {cases, outputWords});
  for (size_t index = 0; index < cases * outputWords; ++index) {
    SCOPED_TRACE(index / outputWords);
    SCOPED_TRACE(index % outputWords);
    const auto expected = reference.values()[index];
    if (expected == undefinedOutput)
      continue;
    const auto actual = sync[index];
    EXPECT_EQ(actual, async[index]);
    if (index % outputWords < attention) {
      const float got = std::bit_cast<float>(actual);
      const float want = std::bit_cast<float>(expected);
      EXPECT_TRUE(std::isfinite(got));
      EXPECT_LE(std::abs(got - want), 1e-5f + 1e-5f * std::abs(want));
    } else {
      EXPECT_EQ(actual, expected);
    }
  }
  const auto dense = sync.begin() + denseAtBound * outputWords;
  const auto fixedResult = sync.begin() + (cases - 1) * outputWords;
  EXPECT_TRUE(std::equal(dense, dense + outputWords, fixedResult));
}

} // namespace
} // namespace udoncl::testing
