#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

size_t udonaten_normal_cpu_gid;
#include "../../libraries/udonaten/device/normal.cl"
#undef log
#undef sin
#undef cos
#undef sqrt

#define EXPECT(condition)                                                      \
  do {                                                                         \
    if (!(condition))                                                          \
      return __LINE__;                                                         \
  } while (0)

struct Block {
  uint32_t word[4];
};

static Block philox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                    uint32_t k0, uint32_t k1) {
  UDONATEN_NORMAL_PHILOX(c0, c1, c2, c3, k0, k1);
  return {{c0, c1, c2, c3}};
}

static bool same(const Block &block, uint32_t w0, uint32_t w1, uint32_t w2,
                 uint32_t w3) {
  return block.word[0] == w0 && block.word[1] == w1 && block.word[2] == w2 &&
         block.word[3] == w3;
}

static std::vector<float> run(int numel, int threads, uint64_t seed,
                              uint64_t offset, float mean, float std_dev) {
  std::vector<float> previous(numel + 3);
  for (size_t i = 0; i < previous.size(); ++i)
    previous[i] = 1234.5f + static_cast<float>(i);
  std::vector<float> output(numel + 3, -1.0f);
  for (udonaten_normal_cpu_gid = 0;
       udonaten_normal_cpu_gid < static_cast<size_t>(numel) + 3;
       ++udonaten_normal_cpu_gid)
    udonaten_normal(previous.data(), output.data(), numel, threads,
                    static_cast<int>(static_cast<uint32_t>(seed)),
                    static_cast<int>(static_cast<uint32_t>(seed >> 32)),
                    static_cast<int>(static_cast<uint32_t>(offset)),
                    static_cast<int>(static_cast<uint32_t>(offset >> 32)), mean,
                    std_dev);
  return output;
}

// PyTorch's grid-stride loop (distribution_elementwise_grid_stride_kernel
// with curand_normal4) as written there: each thread scatters the four
// components of every draw.  The counter arithmetic is 128-bit here.
static std::vector<double> reference(int numel, int threads, uint64_t seed,
                                     uint64_t offset, double mean,
                                     double std_dev) {
  std::vector<double> output(numel, 0.0);
  const float inv = 2.3283064e-10f;
  const float inv_2pi = 2.3283064e-10f * 6.2831855f;
  uint64_t stride = static_cast<uint64_t>(threads) * 4u;
  uint64_t rounded = (static_cast<uint64_t>(numel) + stride - 1) / stride;
  for (uint64_t idx = 0; idx < static_cast<uint64_t>(threads); ++idx)
    for (uint64_t pass = 0; pass < rounded; ++pass) {
      uint64_t low = offset / 4 + pass;
      uint64_t high = idx + (low < pass ? 1u : 0u);
      Block block = philox(
          static_cast<uint32_t>(low), static_cast<uint32_t>(low >> 32),
          static_cast<uint32_t>(high), static_cast<uint32_t>(high >> 32),
          static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
      double normal[4];
      for (int pair = 0; pair < 2; ++pair) {
        float u = static_cast<float>(block.word[2 * pair]) * inv + inv / 2.0f;
        float v = static_cast<float>(block.word[2 * pair + 1]) * inv_2pi +
                  inv_2pi / 2.0f;
        double s = std::sqrt(-2.0 * std::log(static_cast<double>(u)));
        normal[2 * pair] = s * std::sin(static_cast<double>(v));
        normal[2 * pair + 1] = s * std::cos(static_cast<double>(v));
      }
      for (uint64_t ii = 0; ii < 4; ++ii) {
        uint64_t element = pass * stride + ii * threads + idx;
        if (element < static_cast<uint64_t>(numel))
          output[element] = normal[ii] * std_dev + mean;
      }
    }
  return output;
}

static bool matches(int numel, int threads, uint64_t seed, uint64_t offset,
                    float mean, float std_dev) {
  std::vector<float> actual = run(numel, threads, seed, offset, mean, std_dev);
  std::vector<double> expected =
      reference(numel, threads, seed, offset, mean, std_dev);
  for (int i = 0; i < numel; ++i)
    if (std::fabs(actual[i] - expected[i]) >
        2e-5 * std_dev + 1e-5 * std::fabs(expected[i]))
      return false;
  // Fragments past the tensor copy the previous words.
  for (int i = numel; i < numel + 3; ++i)
    if (actual[i] != 1234.5f + static_cast<float>(i))
      return false;
  return true;
}

static int threads_for(int numel) { return (numel + 255) / 256 * 256; }

int main() {
  // Random123 known-answer vectors for philox4x32_10.
  EXPECT(same(philox(0, 0, 0, 0, 0, 0), 0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu,
              0x9b00dbd8u));
  EXPECT(same(philox(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
                     0xffffffffu, 0xffffffffu),
              0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu));
  EXPECT(same(philox(0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u,
                     0xa4093822u, 0x299f31d0u),
              0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u));
  // PyTorch's TestPhiloxDeterministic (cpu_generator_test.cpp): the engine
  // Philox4_32(seed, 0, offset) adds its offset to counter word 0.
  Block torch_a = philox(4, 0, 0, 0, 0, 0);
  EXPECT(torch_a.word[0] == 4013802324u && torch_a.word[1] == 2979262830u);
  Block torch_b = philox(1, 0, 0, 0, 10, 0);
  EXPECT(torch_b.word[0] == 2007330488u && torch_b.word[1] == 2354548925u);

  // torch.manual_seed(0); torch.randn(10, device="cuda") as PyTorch prints
  // it: seed 0 and offset 0, one block of 256 threads.
  const float torch_randn[10] = {-0.9247f, -0.4253f, -2.6438f, 0.1452f,
                                 -0.1209f, -0.5797f, -0.6229f, -0.3284f,
                                 -1.0745f, -0.3631f};
  std::vector<float> first = run(10, threads_for(10), 0, 0, 0.0f, 1.0f);
  for (int i = 0; i < 10; ++i)
    EXPECT(std::fabs(first[i] - torch_randn[i]) <= 5e-5f);

  // The scatter of PyTorch's loop, gathered per element: one pass per
  // thread, a capped grid with passes and a partial last pass, a single
  // thread, mean and std, a 64-bit seed and offset.
  EXPECT(matches(1000, threads_for(1000), 0, 0, 0.0f, 1.0f));
  EXPECT(matches(1000, 64, 42, 8, 0.0f, 1.0f));
  EXPECT(matches(1001, 256, 7, 4096, 0.0f, 1.0f));
  EXPECT(matches(37, 1, 3, 12, 0.0f, 1.0f));
  EXPECT(matches(777, 128, 0x0123456789abcdefull, 0x0000000400000010ull, 2.0f,
                 0.5f));
  // The counter carries from word 0 into word 1 on the next pass.
  EXPECT(matches(600, 64, 5, 4ull * 0xffffffffull, 0.0f, 1.0f));
  EXPECT(matches(600, 64, 5, 0xfffffffffffffffcull, 0.0f, 1.0f));

  // A later offset is a different stream, and the run is deterministic.
  std::vector<float> again = run(10, threads_for(10), 0, 0, 0.0f, 1.0f);
  std::vector<float> next = run(10, threads_for(10), 0, 4, 0.0f, 1.0f);
  EXPECT(std::equal(first.begin(), first.end(), again.begin()));
  EXPECT(!std::equal(first.begin(), first.begin() + 10, next.begin()));

  // The samples are standard normal.
  const int samples = 1 << 18;
  std::vector<float> values =
      run(samples, threads_for(samples), 2024, 0, 0.0f, 1.0f);
  values.resize(samples);
  double sum = 0.0, square = 0.0;
  for (float value : values) {
    EXPECT(std::isfinite(value));
    sum += value;
    square += static_cast<double>(value) * value;
  }
  double mean = sum / samples;
  double variance = square / samples - mean * mean;
  EXPECT(std::fabs(mean) < 0.01);
  EXPECT(std::fabs(variance - 1.0) < 0.01);
  std::sort(values.begin(), values.end());
  double distance = 0.0;
  for (int i = 0; i < samples; ++i) {
    double cdf = 0.5 * std::erfc(-values[i] / std::sqrt(2.0));
    distance = std::max(
        distance,
        std::max(std::fabs(cdf - static_cast<double>(i) / samples),
                 std::fabs(cdf - static_cast<double>(i + 1) / samples)));
  }
  // Kolmogorov-Smirnov at 2^18 samples; 0.0032 is the 0.1% critical value.
  EXPECT(distance < 0.0032);
  return 0;
}
