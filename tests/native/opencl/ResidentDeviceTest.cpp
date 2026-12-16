#include "DeviceTest.h"
#include "Tensor.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace udoncl::testing {
namespace {
constexpr uint32_t width = 8192, height = 2, surface = width * height;
constexpr uint32_t poison = 0x7FC00001;
enum Kernel : uint32_t { scaleAdd = 1, sum2, partial, shift };
using Words = std::vector<uint32_t>;

const char *prologue = R"(Texture2D<float4> _VRC_Input : register(t0);
Texture2D<float4> _VRC_Input1 : register(t1);
cbuffer Params : register(b13) { float scale; float offset; };
uint load(Texture2D<float4> input, uint index) {
  float4 texel = input.Load(int3(int(index % 8192u), int(index / 8192u), 0));
  uint2 bytes = uint2(texel.yw * 65280.0 + texel.xz * 255.0 + 0.5);
  return bytes.x | (bytes.y << 16u);
}
float4 store(uint bits) {
  return float4(bits & 255u, (bits >> 8u) & 255u, (bits >> 16u) & 255u,
                (bits >> 24u) & 255u) / 255.0;
}
float4 frag(float4 position : SV_POSITION) : SV_Target {
  uint i = uint(position.y) * 8192u + uint(position.x);
)";

std::string shader(const std::filesystem::path &directory, const char *name,
                   const char *body) {
  auto path = directory / (std::string(name) + ".hlsl");
  std::ofstream(path) << prologue << body << "}\n";
  return path.string();
}

std::vector<native_opencl::GatherBinding>
bindings(const std::filesystem::path &directory) {
  auto binding = [](uint32_t id, uint32_t scalars, const char *name,
                    std::string path, uint32_t inputs) {
    return native_opencl::GatherBinding{id,   surface, scalars, name,
                                        path, width,   height,  inputs};
  };
  return {
      binding(scaleAdd, 2, "scale_add",
              shader(directory, "scale_add",
                     "  precise float x = asfloat(load(_VRC_Input, i));\n"
                     "  precise float y = x * scale + offset;\n"
                     "  return store(asuint(y));\n"),
              1),
      binding(sum2, 0, "sum2",
              shader(directory, "sum2",
                     "  precise float a = asfloat(load(_VRC_Input, i));\n"
                     "  precise float b = asfloat(load(_VRC_Input1, i));\n"
                     "  precise float c = a + b;\n"
                     "  return store(asuint(c));\n"),
              2),
      // A partial-output kernel: odd words keep the target's words.
      binding(partial, 0, "partial",
              shader(directory, "partial",
                     "  if (i & 1u) discard;\n"
                     "  return store(load(_VRC_Input, i) + 3u);\n"),
              1),
      // Reads the next word: past the surface it reads a zero texel.
      binding(shift, 0, "shift",
              shader(directory, "shift",
                     "  return store(load(_VRC_Input, i + 1u) ^ 0x5u);\n"),
              1),
  };
}

// The Host buffers and what a run does with them.
class Machine {
public:
  virtual ~Machine() = default;
  std::map<uint32_t, Words> memory;
  std::map<uint32_t, uint32_t> pads;
  virtual void create(uint32_t handle, size_t words, uint32_t pad) = 0;
  // The Host writes `words` at `first`; `fill` writes every word.
  virtual void write(uint32_t handle, size_t first, const Words &words) = 0;
  virtual void fill(uint32_t handle, uint32_t word) = 0;
  virtual void draw(uint32_t id, std::vector<uint32_t> inputs, uint32_t output,
                    std::vector<float> scalars) = 0;
  virtual void copy(uint32_t source, uint32_t destination, size_t sourceWord,
                    size_t destinationWord, size_t words) = 0;
  virtual Words read(uint32_t handle) = 0;
};

class CpuMemory final : public Machine {
public:
  void create(uint32_t handle, size_t words, uint32_t pad) override {
    memory[handle] = Words(words, pad);
    pads[handle] = pad;
  }
  void write(uint32_t handle, size_t first, const Words &words) override {
    std::copy(words.begin(), words.end(), memory.at(handle).begin() + first);
  }
  void fill(uint32_t handle, uint32_t word) override {
    std::fill(memory.at(handle).begin(), memory.at(handle).end(), word);
    pads[handle] = word;
  }
  void draw(uint32_t id, std::vector<uint32_t> inputs, uint32_t output,
            std::vector<float> scalars) override {
    auto word = [&](uint32_t handle, size_t index) {
      if (index >= surface)
        return 0u;
      const auto &words = memory.at(handle);
      return index < words.size() ? words[index] : pads.at(handle);
    };
    auto number = [](uint32_t wordBits) {
      float value;
      std::memcpy(&value, &wordBits, sizeof(value));
      return value;
    };
    auto next = memory.at(output);
    for (size_t index = 0; index < next.size(); ++index) {
      const auto raw = word(inputs.front(), index);
      if (id == partial) {
        if (index % 2 == 0)
          next[index] = raw + 3;
      } else if (id == shift) {
        next[index] = word(inputs.front(), index + 1) ^ 0x5u;
      } else {
        const float input = number(raw);
        const float value = id == scaleAdd
                                ? input * scalars[0] + scalars[1]
                                : input + number(word(inputs[1], index));
        std::memcpy(&next[index], &value, sizeof(value));
      }
    }
    memory.at(output) = std::move(next);
  }

  void copy(uint32_t source, uint32_t destination, size_t sourceWord,
            size_t destinationWord, size_t words) override {
    for (size_t word = 0; word < words; ++word)
      memory.at(destination).at(destinationWord + word) =
          memory.at(source).at(sourceWord + word);
  }
  Words read(uint32_t handle) override { return memory.at(handle); }
};

class Resident final : public Machine {
public:
  native_opencl::ResidentMemory resident;
  native_opencl::Session session;
  explicit Resident(const std::filesystem::path &directory)
      : session("", bindings(directory), "", &resident) {}
  void create(uint32_t handle, size_t words, uint32_t pad) override {
    memory[handle] = Words(words, pad);
    pads[handle] = pad;
    resident.track(handle, memory[handle].data(), words, pad);
  }
  void write(uint32_t handle, size_t first, const Words &words) override {
    resident.hostWrite(handle,
                       first == 0 && words.size() >= memory[handle].size());
    std::copy(words.begin(), words.end(), memory.at(handle).begin() + first);
  }
  void fill(uint32_t handle, uint32_t word) override {
    resident.hostWrite(handle, true);
    std::fill(memory.at(handle).begin(), memory.at(handle).end(), word);
    resident.setPadWord(handle, word);
  }
  void draw(uint32_t id, std::vector<uint32_t> inputs, uint32_t output,
            std::vector<float> scalars) override {
    session.drawResident(
        id, inputs.data(), inputs.size(), output,
        reinterpret_cast<const unsigned char *>(scalars.data()),
        scalars.size() * 4);
  }
  void copy(uint32_t source, uint32_t destination, size_t sourceWord,
            size_t destinationWord, size_t words) override {
    resident.copy(source, destination, sourceWord, destinationWord, words);
  }
  Words read(uint32_t handle) override {
    resident.hostRead(handle);
    return memory.at(handle);
  }
};

uint32_t bits(float value) {
  uint32_t word;
  std::memcpy(&word, &value, 4);
  return word;
}

Words pattern(size_t words, uint32_t seed) {
  Words result(words);
  uint32_t state = seed;
  for (auto &word : result) {
    state = state * 1664525u + 1013904223u;
    // Finite floats of moderate magnitude, with some exact small integers.
    word = bits(float(int32_t(state >> 8) % 4096) / 64.0f);
  }
  return result;
}

enum Buffer : uint32_t { A = 0x10, B, C, D, E, S, T };

using Readbacks = std::vector<std::pair<std::string, Words>>;

Readbacks scenario(Machine &m) {
  Readbacks readbacks;
  auto read = [&](uint32_t handle, const std::string &label) {
    readbacks.emplace_back(label, m.read(handle));
  };
  for (uint32_t handle : {A, B, C, D, E})
    m.create(handle, surface, 0);
  // Smaller than the surface: draws read their pad word past their words.
  m.create(S, 10000, poison);
  m.create(T, 10000, poison);
  m.write(A, 0, pattern(surface, 1));
  m.write(S, 0, pattern(10000, 2));
  m.write(T, 0, pattern(10000, 3));
  // A chain whose intermediates the Host never reads.
  m.draw(scaleAdd, {A}, B, {2.0f, 1.0f});
  m.draw(scaleAdd, {B}, C, {0.5f, -3.0f});
  m.draw(sum2, {C, A}, D, {});
  read(D, "chain D");
  // A Host write between draws reaches the next draw.
  m.write(A, 5, Words(16, bits(-7.25f)));
  m.draw(sum2, {A, B}, E, {});
  read(E, "host write E");
  // A Host read after a draw sees its output on both reads.
  read(B, "read B");
  read(B, "read B again");
  // In place: the draw reads its target's words from before the draw.
  m.draw(shift, {D}, D, {});
  read(D, "in-place D");
  // Partial output keeps the target's odd words.
  m.draw(partial, {A}, C, {});
  read(C, "partial C");
  // Buffers shorter than the surface: pad words in, only their words out.
  m.draw(sum2, {S, T}, T, {});
  m.draw(shift, {S}, E, {});
  read(T, "short T");
  read(E, "short shift E");
  // Copies between rows at different column offsets, from a buffer a draw
  // wrote, then from a buffer the Host wrote.
  m.draw(scaleAdd, {C}, D, {3.0f, 0.5f});
  m.copy(D, E, 8000, 8190, 400);
  m.copy(A, E, 3, 16000, 100);
  m.copy(E, E, 8100, 8400, 200); // Within one buffer, not overlapping.
  read(E, "copied E");
  // A whole Host write (a fill) replaces the GPU copy and the pad word.
  m.fill(S, 0x3F800000);
  m.draw(sum2, {S, A}, C, {});
  read(C, "filled S");

  // A Host operation consumes a draw, writes a new buffer, and the Device
  // consumes that value. Negation changes only the sign bit of these floats.
  m.draw(scaleAdd, {C}, D, {0.5f, 2.0f});
  auto negated = m.read(D);
  for (auto &word : negated)
    word ^= 0x80000000u;
  m.write(E, 0, negated);
  m.draw(sum2, {E, A}, B, {});
  read(B, "host transform");
  read(B, "host transform again");
  return readbacks;
}

class ResidentDeviceTest : public DeviceTest {
protected:
  using ShaderCache = std::map<std::string, std::string>;

  static ShaderCache ReadCachedShaders(const std::filesystem::path &directory) {
    ShaderCache result;
    if (std::filesystem::exists(directory)) {
      for (const auto &entry : std::filesystem::directory_iterator(directory)) {
        std::ifstream file(entry.path(), std::ios::binary);
        result.emplace(entry.path().filename().string(),
                       std::string(std::istreambuf_iterator<char>(file),
                                   std::istreambuf_iterator<char>()));
      }
    }
    return result;
  }
};

TEST_F(ResidentDeviceTest, ReadsBackCopiesPaddingAndInPlaceWrites) {
#ifdef _WIN32
  CpuMemory cpu;
  const auto expected = scenario(cpu);
  Resident run(outputDirectory());
  ASSERT_TRUE(run.resident.onDevice());
  const auto actual = scenario(run);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t index = 0; index < actual.size(); ++index) {
    const auto &[label, words] = expected[index];
    SCOPED_TRACE(label);
    EXPECT_EQ(actual[index].first, label);
    EXPECT_TRUE(
        ExpectExact(Tensor<uint32_t>({words.size()}, actual[index].second),
                    Tensor<uint32_t>({words.size()}, words)));
  }
#else
  GTEST_SKIP() << "This fixture compiles HLSL through the D3D11 renderer";
#endif
}

TEST_F(ResidentDeviceTest, RejectsBuffersLargerThanTheDeviceBudget) {
#ifdef _WIN32
  ASSERT_EQ(_putenv_s("UDONCL_NATIVE_RESIDENT_BYTES", "100000"), 0);
  try {
    Resident run(outputDirectory());
    ASSERT_TRUE(run.resident.onDevice());
    run.create(A, surface, 0);
    run.create(B, surface, 0);
    run.draw(scaleAdd, {A}, B, {1.0f, 0.0f});
    ADD_FAILURE()
        << "Device accepted a buffer plan beyond the configured budget";
  } catch (const std::exception &failure) {
    EXPECT_NE(std::string(failure.what()).find("budget"), std::string::npos)
        << failure.what();
  }
#else
  GTEST_SKIP() << "This fixture compiles HLSL through the D3D11 renderer";
#endif
}

TEST_F(ResidentDeviceTest, ReusesShaderCacheAndReplacesStaleEntries) {
#ifdef _WIN32
  const auto cache = outputDirectory() / "shaders";
  ASSERT_EQ(_putenv_s("UDONCL_NATIVE_SHADER_CACHE", cache.string().c_str()), 0);
  {
    Resident first(outputDirectory());
  }
  const auto compiled = ReadCachedShaders(cache);
  ASSERT_FALSE(compiled.empty());
  {
    Resident second(outputDirectory());
  }
  EXPECT_EQ(ReadCachedShaders(cache), compiled);
  for (const auto &entry : std::filesystem::directory_iterator(cache))
    std::ofstream(entry.path(), std::ios::binary) << "stale";
  {
    Resident stale(outputDirectory());
  }
  EXPECT_EQ(ReadCachedShaders(cache), compiled);
#else
  GTEST_SKIP() << "This fixture compiles HLSL through the D3D11 renderer";
#endif
}

} // namespace
} // namespace udoncl::testing
