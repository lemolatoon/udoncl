#include "DeviceTest.h"
#include "Tensor.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include "Reference.h"

#include <bit>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string_view>
#include <tuple>

extern "C" {
extern size_t md_cpu_gid;
void md_drift(const float *, float *, float, float, float, float, float, float,
              float, float, float, float, float, float, float, float);
void md_kick(const float *, float *, float, float, float, float, float, float,
             float, float, float, float, float, float, float, float);
}

namespace udoncl::testing {
namespace {
namespace fs = std::filesystem;
using namespace md_crystal;

constexpr float dt = .001f;
constexpr uint32_t drift = 10, kick = 11;
constexpr uint32_t stateBuffer = 1, predictedBuffer = 2;
using Payload = std::array<float, 14>;
using WordState = std::array<uint32_t, words>;
static_assert(sizeof(State) == sizeof(WordState));

struct Point {
  float x, y, z;
};
constexpr Point off{-100, -100, -100};

void cpuStep(decltype(md_drift) &kernel, const State &input, State &output,
             const Payload &values) {
  for (md_cpu_gid = 0; md_cpu_gid < words; ++md_cpu_gid)
    std::apply(
        [&](auto... scalar) { kernel(input.data(), output.data(), scalar...); },
        values);
}

std::string toolPath(const fs::path &path) {
  const auto utf8 = path.u8string();
  return {utf8.begin(), utf8.end()};
}

class MdCrystalDeviceTest : public DeviceTest {
protected:
  void SetUp() override {
    DeviceTest::SetUp();
    if (HasFatalFailure())
      return;
    const auto source = sourceDirectory() /
                        "tests/infrastructure/fixtures/md-crystal/device.cl";
    const auto object = outputDirectory() / "md-crystal.bc";
    auto result = CompileDeviceOpenCL(source, object);
    ASSERT_EQ(result.exitCode, 0) << result;
    std::vector<native_opencl::GatherBinding> kernels;
    std::string vertex;
    for (const auto &[id, entry] :
         {std::pair{drift, "md_drift"}, std::pair{kick, "md_kick"}}) {
      const auto config = outputDirectory() / (std::string(entry) + ".json");
      std::ofstream(config)
          << "{\"schema_version\":1,\"profile\":\"gather-f32\",\"kernel\":\""
          << entry << "\",\"kernel_id\":" << id << ",\"words\":" << words
          << ",\"global_size\":[256,1,1],\"local_size\":[1,1,1],"
             "\"global_offset\":[0,0,0]}";
      const auto bundle = outputDirectory() / entry;
      result = Run(compiler(),
                   {"--emit-native-device-bundle", toolPath(config),
                    "--device-llvm", toolPath(object), "-o", toolPath(bundle)});
      ASSERT_EQ(result.exitCode, 0) << result;
      result = PrepareNativeShaders(bundle);
      ASSERT_EQ(result.exitCode, 0) << result;
      auto fragment =
          bundle / "kernels" / ("kernel_" + std::to_string(id) + ".hlsl");
#ifndef _WIN32
      fragment.replace_extension(".spv");
      vertex = toolPath(bundle / "fullscreen.spv");
#endif
      kernels.push_back({id, words, 14, entry, toolPath(fragment), words, 1});
    }
#ifndef _WIN32
    if (const auto icd = SoftwareVulkanIcd(); !icd.empty()) {
      const std::string path = toolPath(icd);
      setenv("VK_DRIVER_FILES", path.c_str(), 0);
      setenv("VK_ICD_FILENAMES", path.c_str(), 0);
    }
#endif
    memory = std::make_unique<native_opencl::ResidentMemory>();
    session = std::make_unique<native_opencl::Session>("", std::move(kernels),
                                                       vertex, memory.get());
    memory->track(stateBuffer, state.data(), state.size());
    memory->track(predictedBuffer, predicted.data(), predicted.size());
    initial = initialState(box);
    reset(initial);
  }

  Point center() const { return {box / 2, box / 2, box / 2}; }

  Payload payload(Point first = off, Point second = off, float radius = 1.7f,
                  float amplitude = 0, float cooling = 0) const {
    return {dt,      box,       box,      box,         first.x,
            first.y, first.z,   second.x, second.y,    second.z,
            radius,  amplitude, cooling,  float(frame)};
  }

  void reset(const State &data) {
    memory->hostWrite(stateBuffer, true);
    state = std::bit_cast<WordState>(data);
    frame = 0;
  }

  void driftOnce(const Payload &scalars) {
    draw(drift, stateBuffer, predictedBuffer, scalars);
  }

  void step(unsigned count, Point first = off, Point second = off,
            float radius = 1.7f, float amplitude = 0, float cooling = 0) {
    for (unsigned step = 0; step < count; ++step) {
      const auto values = payload(first, second, radius, amplitude, cooling);
      driftOnce(values);
      draw(kick, predictedBuffer, stateBuffer, values);
      ++frame;
    }
  }

  State read(bool halfStep = false) {
    memory->hostRead(halfStep ? predictedBuffer : stateBuffer);
    return std::bit_cast<State>(halfStep ? predicted : state);
  }

  float box = 0;
  State initial{};

private:
  void draw(uint32_t id, uint32_t input, uint32_t output,
            const Payload &scalars) {
    session->drawResident(
        id, &input, 1, output,
        reinterpret_cast<const unsigned char *>(scalars.data()),
        sizeof(scalars));
  }

  std::unique_ptr<native_opencl::ResidentMemory> memory;
  std::unique_ptr<native_opencl::Session> session;
  WordState state{}, predicted{};
  unsigned frame = 0;
};

TEST_F(MdCrystalDeviceTest, DriftMatchesThePotentialDerivative) {
  State displaced = initial;
  displaced[stride * 27] += .043f;
  displaced[stride * 27 + 1] += .027f;
  displaced[stride * 27 + 2] -= .031f;
  reset(displaced);
  driftOnce(payload());
  const auto actual = read(true);
  for (unsigned axis = 0; axis < 3; ++axis) {
    SCOPED_TRACE(axis);
    State plus = displaced, minus = displaced;
    unsigned word = stride * 27 + axis;
    plus[word] += .001f;
    minus[word] -= .001f;
    const double expected =
        -(energy(plus, box) - energy(minus, box)) / (plus[word] - minus[word]);
    const double force = (actual[word + 4] - displaced[word + 4]) / (.5 * dt);
    EXPECT_NEAR(force, expected, .004 + std::abs(expected) * .003);
  }
}

TEST_F(MdCrystalDeviceTest, TracksTheCpuTrajectoryForFortySteps) {
  State expected = initial, intermediate{};
  for (unsigned i = 0; i < 40; ++i) {
    SCOPED_TRACE(i);
    const auto values = payload(center(), off, 1.7f, .01f);
    cpuStep(md_drift, expected, intermediate, values);
    cpuStep(md_kick, intermediate, expected, values);
    step(1, center(), off, 1.7f, .01f);
    auto actual = read();
    for (unsigned word = 0; word < words; ++word)
      if (word % stride < 3)
        actual[word] = expected[word] +
                       float(minimumImage(actual[word] - expected[word], box));
    const Tensor<float> gpu({particles, stride},
                            {actual.begin(), actual.end()});
    const Tensor<float> cpu({particles, stride},
                            {expected.begin(), expected.end()});
    EXPECT_TRUE(ExpectNear(gpu, cpu, .003f, 0.f));
  }
}

TEST_F(MdCrystalDeviceTest, ConservesEnergyAndMomentumForThreeHundredSteps) {
  const double initialEnergy = energy(initial, box);
  const auto initialMomentum = momentum(initial);
  for (unsigned chunk = 0; chunk < 10; ++chunk) {
    SCOPED_TRACE((chunk + 1) * 30);
    step(30);
    const auto state = read();
    const auto currentMomentum = momentum(state);
    EXPECT_LE(std::abs(energy(state, box) - initialEnergy) /
                  std::abs(initialEnergy),
              3e-4);
    const double momentumDrift =
        std::hypot(currentMomentum[0] - initialMomentum[0],
                   currentMomentum[1] - initialMomentum[1],
                   currentMomentum[2] - initialMomentum[2]);
    EXPECT_LE(momentumDrift, 2e-3);
  }
}

TEST_F(MdCrystalDeviceTest, HeatsTheCrystalLocally) {
  const auto at = center();
  step(300);
  const double control = localKinetic(read(), at.x, at.y, at.z, true, 1.7f);
  step(800, at, off, 1.7f, .04f);
  EXPECT_GT(localKinetic(read(), at.x, at.y, at.z, true, 1.7f), control * 1.5);
}

TEST_F(MdCrystalDeviceTest, MeltsFlowsAndRefreezes) {
  EXPECT_EQ(std::string_view(
                phaseName(temperature(initial), bondOrder6(initial, box))),
            "ice");
  const auto at = center();
  step(2000, at, at, 100, .04f);
  const auto liquid = read();
  EXPECT_EQ(
      std::string_view(phaseName(temperature(liquid), bondOrder6(liquid, box))),
      "liquid");
  EXPECT_GE(meanY(initial) - meanY(liquid), .2);
  step(6000, off, off, 1.7f, 0, 1);
  const auto frozen = read();
  EXPECT_EQ(
      std::string_view(phaseName(temperature(frozen), bondOrder6(frozen, box))),
      "ice");
  EXPECT_LT(temperature(frozen), .01);
}

TEST_F(MdCrystalDeviceTest, RestoresTheInitialStateAfterEightInteractiveSteps) {
  const Tensor<float> start({particles, stride},
                            {initial.begin(), initial.end()});
  step(8, {4.5f, 3.8f, 0}, off, 1.7f, .04f, 1.25f);
  const auto later = read();
  EXPECT_NE(later, initial);
  EXPECT_EQ(
      std::string_view(phaseName(temperature(later), bondOrder6(later, box))),
      "ice");
  reset(initial);
  const auto restored = read();
  EXPECT_TRUE(ExpectBitwiseEqual(
      Tensor<float>({particles, stride}, {restored.begin(), restored.end()}),
      start));
}

} // namespace
} // namespace udoncl::testing
