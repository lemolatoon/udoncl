#include "DeviceTest.h"
#include "Tensor.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include "WaterDeviceReference.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string_view>

namespace udoncl::testing {
namespace {
using namespace water;
namespace fs = std::filesystem;

constexpr uint32_t surfaceWidth = 8192;

enum Kernel { Count, List, Mutual, ComputeForce, Drift, Kick, Order, Fraction };
constexpr const char *kernelNames[] = {
    "water_neighbor_count", "water_neighbor_build", "water_neighbor_mutual",
    "water_force",          "water_drift",          "water_kick",
    "water_order",          "water_liquid_fraction"};
using Words = std::vector<uint32_t>;
using FractionRow = std::array<uint32_t, 4>;

template <typename T> uint32_t word(T value) {
  static_assert(sizeof(T) == sizeof(uint32_t));
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

template <typename T> Words asWords(const T &data) {
  static_assert(sizeof(typename T::value_type) % 4 == 0);
  Words words(data.size() * sizeof(typename T::value_type) / 4);
  std::memcpy(words.data(), data.data(), words.size() * 4);
  return words;
}

template <typename Row> std::vector<Row> asRows(const Words &words) {
  if (words.size() % (sizeof(Row) / 4) != 0)
    throw std::runtime_error("Water readback has a partial row");
  std::vector<Row> rows(words.size() * 4 / sizeof(Row));
  std::memcpy(rows.data(), words.data(), words.size() * 4);
  return rows;
}

template <typename T, size_t columns>
void compare(const std::vector<std::array<T, columns>> &actual,
             const std::vector<std::array<T, columns>> &expected) {
  const auto tensor = [](const auto &rows) {
    std::vector<T> flat;
    for (const auto &row : rows)
      flat.insert(flat.end(), row.begin(), row.end());
    return Tensor<T>({rows.size(), columns}, std::move(flat));
  };
  EXPECT_TRUE(ExpectExact(tensor(actual), tensor(expected)));
}

class WaterDeviceTest : public DeviceTest {
protected:
  void LoadShaders(std::initializer_list<Kernel> requested) {
    const auto source = buildDirectory() /
                        "tests/water-md-example/unity/udoncl/"
                        "water-md-unity-library/artifact";
    const auto artifact = outputDirectory() / "artifact";
    fs::create_directories(artifact / "kernels");
    auto manifest =
        llvm::MemoryBuffer::getFile((source / "manifest.json").string());
    ASSERT_TRUE(manifest) << source.string();
    auto parsed = llvm::json::parse((*manifest)->getBuffer());
    if (!parsed) {
      FAIL() << llvm::toString(parsed.takeError());
    }
    const auto *root = parsed->getAsObject();
    ASSERT_NE(root, nullptr);
    const auto *device = root->getObject("device");
    ASSERT_NE(device, nullptr);
    const auto *kernels = device->getArray("kernels");
    ASSERT_NE(kernels, nullptr);
    std::vector<native_opencl::GatherBinding> bindings;
    for (const auto kind : requested) {
      SCOPED_TRACE(kernelNames[kind]);
      const llvm::json::Object *kernel = nullptr;
      for (const auto &entry : *kernels) {
        const auto *fields = entry.getAsObject();
        if (fields && fields->getString("name") == kernelNames[kind])
          kernel = fields;
      }
      ASSERT_NE(kernel, nullptr);
      const auto id = kernel->getInteger("id");
      ASSERT_TRUE(id);
      ids[kind] = uint32_t(*id);
      const auto *global = kernel->getArray("global_size");
      ASSERT_NE(global, nullptr);
      ASSERT_EQ(global->size(), 3u);
      const uint32_t width = uint32_t((*global)[0].getAsInteger().value_or(0));
      const uint32_t height = uint32_t((*global)[1].getAsInteger().value_or(0));
      ASSERT_GT(width, 0u);
      ASSERT_LE(width, surfaceWidth);
      ASSERT_GT(height, 0u);
      const auto *target = kernel->getObject("target_texture");
      ASSERT_NE(target, nullptr);
      ASSERT_EQ(target->getString("format"), "rgba32_float");
      const auto *args = kernel->getArray("args");
      ASSERT_NE(args, nullptr);
      uint32_t inputs = 0, scalars = 0, inputRows = 1;
      for (const auto &arg : *args) {
        const auto *fields = arg.getAsObject();
        ASSERT_NE(fields, nullptr);
        if (fields->getString("kind") != "buffer") {
          ++scalars;
        } else if (fields->getString("access") == "read") {
          ++inputs;
          const auto bytes = fields->getInteger("required_bytes").value_or(0);
          ASSERT_GT(bytes, 0);
          inputRows =
              std::max(inputRows, uint32_t((bytes + 4 * surfaceWidth - 1) /
                                           (4 * surfaceWidth)));
        }
      }
      const auto relative = "kernels/kernel_" + std::to_string(*id) + ".hlsl";
      auto fragment = artifact / relative;
      fs::copy_file(source / relative, fragment);
#ifndef _WIN32
      fragment.replace_extension(".spv");
#endif
      native_opencl::GatherBinding binding{
          ids[kind],         width * height, scalars, kernelNames[kind],
          fragment.string(), surfaceWidth,   height,  inputs};
      binding.globalWidth = width;
      binding.globalHeight = height;
      binding.texelWords = 4;
      binding.inputHeight = inputRows;
      bindings.push_back(binding);
      geometries[kind] = {width * height, inputRows * surfaceWidth};
    }
    const auto result = PrepareNativeShaders(artifact);
    ASSERT_EQ(result.exitCode, 0) << result;
    std::string vertex;
#ifndef _WIN32
    if (const auto icd = SoftwareVulkanIcd(); !icd.empty()) {
      ASSERT_EQ(setenv("VK_DRIVER_FILES", icd.c_str(), 0), 0);
      ASSERT_EQ(setenv("VK_ICD_FILENAMES", icd.c_str(), 0), 0);
    }
    vertex = (artifact / "fullscreen.spv").string();
#else
    ASSERT_EQ(_putenv_s("UDONCL_NATIVE_SHADER_CACHE",
                        (outputDirectory() / "shader-cache").string().c_str()),
              0);
#endif
    session = std::make_unique<native_opencl::Session>("", bindings, vertex);
  }

  Words Draw(Kernel kernel, std::initializer_list<Words> input,
             std::initializer_list<uint32_t> scalars = {}) {
    const auto [words, inputWords] = geometries.at(kernel);
    std::vector<Words> padded(input);
    std::vector<const unsigned char *> pointers;
    for (auto &data : padded) {
      data.resize(inputWords);
      pointers.push_back(reinterpret_cast<const unsigned char *>(data.data()));
    }
    Words output(words, 0xdeadbeefu);
    if (!session->drawGather(
            ids.at(kernel), pointers.data(), pointers.size(), words * 4,
            reinterpret_cast<const unsigned char *>(scalars.begin()),
            scalars.size() * 4,
            reinterpret_cast<unsigned char *>(output.data())))
      throw std::runtime_error(std::string("Water Device draw failed: ") +
                               kernelNames[kernel]);
    return output;
  }

  Words BuildList(const Words &state) {
    auto counts = Draw(Count, {state});
    return Draw(List, {state, counts});
  }
  Words BuildMutual(const Words &state) {
    return Draw(Mutual, {BuildList(state)});
  }

  void CheckNeighbors(Kernel last) {
    for (const bool dense : {false, true}) {
      SCOPED_TRACE(dense ? "dense" : "ice");
      const auto state =
          ice(random(), 250.0, dense ? 0.25 : 0.15, dense ? 0.88 : 1.0);
      const auto raw = asWords(state);
      const auto expected = findNeighbors(state);
      if (last == Count) {
        const auto counts = asRows<std::array<uint32_t, 4>>(Draw(Count, {raw}));
        compare(counts, expected.counts);
        size_t overflow = 0;
        for (const auto &row : counts) {
          const auto count = std::accumulate(row.begin(), row.end(), size_t(0));
          overflow += std::max(count, neighbors) - neighbors;
        }
        if (dense)
          EXPECT_GT(overflow, 1000u);
      } else if (last == List) {
        compare(asRows<std::array<uint32_t, neighbors>>(BuildList(raw)),
                expected.list);
      } else {
        const auto filtered =
            asRows<std::array<uint32_t, neighbors>>(BuildMutual(raw));
        compare(filtered, expected.mutual);
        size_t dropped = 0;
        for (size_t i = 0; i < filtered.size(); ++i) {
          for (size_t slot = 0; slot < neighbors; ++slot) {
            const auto j = filtered[i][slot];
            dropped += j == empty && expected.list[i][slot] != empty;
            if (j != empty) {
              ASSERT_LT(j, filtered.size());
              EXPECT_TRUE(std::find(filtered[j].begin(), filtered[j].end(),
                                    i) != filtered[j].end());
            }
          }
        }
        if (dense)
          EXPECT_GT(dropped, 0u);
      }
    }
  }

  template <typename T, size_t columns>
  static Tensor<T> tensor(const std::vector<std::array<T, columns>> &rows) {
    std::vector<T> flat;
    for (const auto &row : rows)
      flat.insert(flat.end(), row.begin(), row.end());
    return Tensor<T>({rows.size(), columns}, std::move(flat));
  }

  static std::vector<FractionRow> LiquidCells(const State &state,
                                              const Forces &orders) {
    std::vector<FractionRow> cells(cellCount);
    for (size_t index = 0; index < state.size(); ++index) {
      auto &entry = cells[cell(state[index])];
      ++entry[1];
      entry[2] += orders[index][0] < liquidOrder;
    }
    for (auto &entry : cells)
      if (entry[1])
        entry[0] = (entry[2] * 1000 + entry[1] / 2) / entry[1];
    return cells;
  }

  std::pair<State, Forces> IntegratorInputs() {
    auto state = ice(random(), 600.0, 0.15);
    std::uniform_real_distribution<float> wall(0.0f, 0.05f);
    std::uniform_real_distribution<float> crossing(0.01f, 0.02f);
    for (size_t axis = 0; axis < 3; ++axis)
      for (size_t i = 0; i < 32; ++i) {
        auto &low = state[64 * axis + i];
        auto &high = state[64 * axis + 32 + i];
        low[axis] = wall(random());
        low[axis + 4] = -crossing(random());
        high[axis] = float(box[axis]) - wall(random());
        high[axis + 4] = crossing(random());
      }
    std::normal_distribution<float> normal;
    Forces force(state.size());
    for (auto &f : force)
      f = {30 * normal(random()), 30 * normal(random()), 30 * normal(random()),
           normal(random())};
    return {std::move(state), std::move(force)};
  }

  static void CompareState(const State &actual, const State &expected) {
    ASSERT_EQ(actual.size(), expected.size());
    std::vector<Vec> actualPosition, actualVelocity, expectedPosition,
        expectedVelocity;
    for (size_t i = 0; i < actual.size(); ++i) {
      actualPosition.push_back(position(actual[i]));
      actualVelocity.push_back(velocity(actual[i]));
      expectedPosition.push_back(position(expected[i]));
      expectedVelocity.push_back(velocity(expected[i]));
      EXPECT_EQ(actual[i][3], 0.0f) << i;
      EXPECT_EQ(actual[i][7], 0.0f) << i;
    }
    EXPECT_TRUE(
        ExpectNear(tensor(actualPosition), tensor(expectedPosition), 3e-5, 0));
    EXPECT_TRUE(
        ExpectNear(tensor(actualVelocity), tensor(expectedVelocity), 1e-7, 0));
  }

  struct Simulation {
    WaterDeviceTest &device;
    Words state, temperature, mutual, force;
    float dt, friction;
    uint32_t seed, step = 0;

    Simulation(WaterDeviceTest &device, const State &initial, const Grid &grid,
               float dt, float friction, uint32_t seed)
        : device(device), state(asWords(initial)), temperature(asWords(grid)),
          mutual(device.BuildMutual(state)),
          force(device.Draw(ComputeForce, {state, mutual})), dt(dt),
          friction(friction), seed(seed) {}

    void Advance(unsigned count) {
      for (unsigned i = 0; i < count; ++i) {
        if (step != 0 && step % 10 == 0)
          mutual = device.BuildMutual(state);
        auto next = device.Draw(Drift, {state, force, temperature},
                                {word(dt), word(0.0f)});
        force = device.Draw(ComputeForce, {next, mutual});
        state = device.Draw(Kick, {next, force, temperature},
                            {word(dt), word(0.0f), word(friction), step, seed});
        ++step;
      }
    }

    void SetTemperature(const Grid &grid) { temperature = asWords(grid); }
    State ReadState() const { return asRows<Particle>(state); }

    double KineticTemperature() const {
      const auto particles = ReadState();
      double squaredSpeed = 0;
      for (const auto &p : particles)
        squaredSpeed += dot(velocity(p), velocity(p));
      return mass * squaredSpeed / (kcal * 3 * particles.size() * kb);
    }

    double TotalEnergyPerParticle() const {
      const auto forceRows = asRows<Force>(force);
      const double potential = std::accumulate(
          forceRows.begin(), forceRows.end(), 0.0,
          [](double sum, const Force &row) { return sum + row[3]; });
      return 1.5 * kb * KineticTemperature() + potential / particleCount;
    }

    std::pair<Forces, std::vector<FractionRow>> ReadOrderAndLiquid() {
      const auto order = device.Draw(Order, {state, device.BuildMutual(state)});
      const auto fractions = device.Draw(Fraction, {state, order});
      return {asRows<Force>(order), asRows<FractionRow>(fractions)};
    }
  };

private:
  std::map<Kernel, uint32_t> ids;
  std::map<Kernel, std::pair<uint32_t, uint32_t>> geometries;
  std::unique_ptr<native_opencl::Session> session;
};

TEST_F(WaterDeviceTest, CountsNeighborsAndExposesDenseOverflow) {
  ASSERT_NO_FATAL_FAILURE(LoadShaders({Count}));
  CheckNeighbors(Count);
}

TEST_F(WaterDeviceTest, BuildsNeighborListsNearestBandFirst) {
  ASSERT_NO_FATAL_FAILURE(LoadShaders({Count, List}));
  CheckNeighbors(List);
}

TEST_F(WaterDeviceTest, FiltersNonreciprocalNeighbors) {
  ASSERT_NO_FATAL_FAILURE(LoadShaders({Count, List, Mutual}));
  CheckNeighbors(Mutual);
}

TEST_F(WaterDeviceTest, MatchesAnalyticalForcesAndEnergyAtTheCutoff) {
  ASSERT_NO_FATAL_FAILURE(LoadShaders({Count, List, Mutual, ComputeForce}));
  for (unsigned scenario = 0; scenario < 4; ++scenario) {
    SCOPED_TRACE(scenario);
    auto state = ice(random(), 250.0,
                     scenario == 1   ? 0.3
                     : scenario == 2 ? 0.25
                                     : 0.15,
                     scenario == 2 ? 0.88 : 1.0);
    if (scenario == 3) {
      state[0] = pack({20.0, 80.0, 20.0}, {});
      state[1] =
          pack({20.813142776489258, 79.1456298828125, 24.141834259033203}, {});
      const float cutoff32 = 1.8f * 2.3925f;
      const auto r2 = squaredDistance(state[0], state[1]);
      ASSERT_LT(r2, cutoff32 * cutoff32);
      ASSERT_EQ(std::sqrt(r2), cutoff32);
    }
    const auto raw = asWords(state);
    const auto reciprocal = BuildMutual(raw);
    const auto expectedList = findNeighbors(state).mutual;
    compare(asRows<std::array<uint32_t, neighbors>>(reciprocal), expectedList);
    const auto expected = forces(state, expectedList);
    const auto actual = asRows<Force>(Draw(ComputeForce, {raw, reciprocal}));
    std::vector<Vec> forceExpected, forceActual;
    std::vector<double> energyExpected, energyActual;
    Vec total{};
    for (size_t i = 0; i < state.size(); ++i) {
      forceExpected.push_back({expected[i][0], expected[i][1], expected[i][2]});
      forceActual.push_back({actual[i][0], actual[i][1], actual[i][2]});
      energyExpected.push_back(expected[i][3]);
      energyActual.push_back(actual[i][3]);
      total = total + forceActual.back();
    }
    EXPECT_TRUE(
        ExpectNear(tensor(forceActual), tensor(forceExpected), 2e-3, 0));
    EXPECT_TRUE(ExpectNear(Tensor<double>({state.size()}, energyActual),
                           Tensor<double>({state.size()}, energyExpected), 2e-4,
                           0));
    EXPECT_NEAR(
        std::accumulate(energyActual.begin(), energyActual.end(), 0.0),
        std::accumulate(energyExpected.begin(), energyExpected.end(), 0.0),
        2e-4 * state.size());
    for (double component : total)
      EXPECT_NEAR(component, 0.0, 2e-2);
  }
}

TEST_F(WaterDeviceTest,
       MeasuresTetrahedralOrderForIceDisorderedAndSparseStates) {
  ASSERT_NO_FATAL_FAILURE(LoadShaders({Count, List, Mutual, Order}));
  for (unsigned scenario = 0; scenario < 3; ++scenario) {
    SCOPED_TRACE(scenario);
    const auto state = ice(random(), 250.0, scenario == 1 ? 0.3 : 0.15,
                           scenario == 2 ? 1.12 : 1.0);
    const auto raw = asWords(state);
    const auto mutual = BuildMutual(raw);
    const auto actual = asRows<Force>(Draw(Order, {raw, mutual}));
    const auto list = asRows<std::array<uint32_t, neighbors>>(mutual);
    std::vector<float> observed, expected;
    for (size_t i = 0; i < state.size(); ++i) {
      const auto value = order(state, list, i);
      observed.push_back(actual[i][0]);
      expected.push_back(value[0]);
      EXPECT_EQ(actual[i][1], value[1]);
      EXPECT_EQ(actual[i][2], 0);
      EXPECT_EQ(actual[i][3], 0);
    }
    EXPECT_TRUE(ExpectNear(Tensor<float>({state.size()}, observed),
                           Tensor<float>({state.size()}, expected), 1e-5, 0));
    if (scenario == 0)
      EXPECT_GT(std::accumulate(observed.begin(), observed.end(), 0.0) /
                    observed.size(),
                0.9);
    if (scenario == 2) {
      const auto zero = std::count(expected.begin(), expected.end(), 0.0f);
      EXPECT_GT(zero, 0);
      EXPECT_LT(size_t(zero), state.size());
    }
  }
}

TEST_F(WaterDeviceTest, CountsAndRoundsLiquidParticlesPerCell) {
  ASSERT_NO_FATAL_FAILURE(LoadShaders({Count, List, Mutual, Order, Fraction}));
  auto state = ice(random(), 250.0, 0.15);
  std::normal_distribution<float> disorder(0.0f, 0.35f);
  for (auto &p : state)
    if (p[0] < 0.5 * box[0])
      for (size_t axis = 0; axis < 3; ++axis)
        p[axis] = std::clamp(p[axis] + disorder(random()), 0.01f,
                             float(box[axis] - 0.01));
  const auto raw = asWords(state);
  const auto q = Draw(Order, {raw, BuildMutual(raw)});
  const auto expected = LiquidCells(state, asRows<Force>(q));
  const auto actual = asRows<FractionRow>(Draw(Fraction, {raw, q}));
  compare(actual, expected);
  std::array<size_t, 2> occupied{}, shares{};
  size_t population = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    population += actual[i][1];
    const unsigned region = i % gridSide < gridSide / 2 ? 0 : 1;
    if (actual[i][1]) {
      ++occupied[region];
      shares[region] += actual[i][0];
    }
  }
  EXPECT_EQ(population, particleCount);
  ASSERT_GT(occupied[0], 0u);
  ASSERT_GT(occupied[1], 0u);
  EXPECT_GT(double(shares[0]) / occupied[0], double(shares[1]) / occupied[1]);
}

TEST_F(WaterDeviceTest, DriftsParticlesAndReflectsAllSixWalls) {
  ASSERT_NO_FATAL_FAILURE(LoadShaders({Drift}));
  const auto [state, force] = IntegratorInputs();
  Grid grid;
  const uint32_t values[] = {2000, 2750, 3000, 4500};
  for (size_t i = 0; i < grid.size(); ++i)
    grid[i] = values[i % 4];
  constexpr float dt = 10.0f, gravity = 1e-4f;
  const auto actual = asRows<Particle>(
      Draw(Drift, {asWords(state), asWords(force), asWords(grid)},
           {word(dt), word(gravity)}));
  State expected;
  size_t reflections = 0;
  for (size_t i = 0; i < state.size(); ++i) {
    const Particle &p = state[i];
    expected.push_back(drift(p, force[i], grid, dt, gravity));
    const auto unbounded =
        position(p) +
        dt *
            (velocity(p) + (0.5 * dt) * accelerate(p, force[i], grid, gravity));
    for (size_t axis = 0; axis < 3; ++axis) {
      reflections += unbounded[axis] < 0 || unbounded[axis] > box[axis];
      EXPECT_GE(actual[i][axis], 0.0f);
      EXPECT_LE(actual[i][axis], box[axis]);
    }
  }
  EXPECT_GE(reflections, 150u);
  CompareState(actual, expected);
}

TEST_F(WaterDeviceTest, MatchesSeededLangevinAndDeterministicKicks) {
  ASSERT_NO_FATAL_FAILURE(LoadShaders({Kick}));
  auto [state, force] = IntegratorInputs();
  constexpr float dt = 10.0f;
  for (size_t i = 0; i < state.size(); ++i)
    state[i] = drift(state[i], force[i], uniformGrid(2000), dt, 0);
  std::uniform_int_distribution<uint32_t> temperature(0, 6000);
  Grid grid;
  for (auto &cell : grid)
    cell = temperature(random());
  for (const bool langevin : {false, true}) {
    SCOPED_TRACE(langevin);
    const float gravity = langevin ? 1e-4f : 0.0f;
    const float friction = langevin ? 0.01f : 0.0f;
    const uint32_t step = langevin ? 37 : 38, seed = 12345;
    const auto actual = asRows<Particle>(
        Draw(Kick, {asWords(state), asWords(force), asWords(grid)},
             {word(dt), word(gravity), word(friction), step, seed}));
    State expected;
    for (uint32_t i = 0; i < state.size(); ++i) {
      EXPECT_EQ(position(actual[i]), position(state[i]));
      expected.push_back(
          kick(state[i], force[i], grid, dt, gravity, friction, step, seed, i));
    }
    CompareState(actual, expected);
  }
}

TEST_F(WaterDeviceTest, ThermostatSamplesTheTwoLocalTemperatureDistributions) {
  ASSERT_NO_FATAL_FAILURE(LoadShaders({Kick}));
  const auto state = ice(random(), 0.0);
  Grid grid;
  for (size_t i = 0; i < grid.size(); ++i)
    grid[i] = i % 2 ? 4500 : 1500;
  const auto actual = asRows<Particle>(
      Draw(Kick, {asWords(state), asWords(Forces(state.size())), asWords(grid)},
           {word(10.0f), 0, word(2.0f), 5, 99}));
  std::array<double, 2> sampleCount{}, sum{}, squares{};
  for (size_t i = 0; i < state.size(); ++i) {
    const auto region = cell(state[i]) % 2;
    for (const double v : velocity(actual[i])) {
      ++sampleCount[region];
      sum[region] += v;
      squares[region] += v * v;
    }
  }
  for (unsigned region = 0; region < 2; ++region) {
    SCOPED_TRACE(region);
    ASSERT_GT(sampleCount[region], 0);
    const auto variance = kb * (region ? 450.0 : 150.0) * kcal / mass;
    EXPECT_NEAR(squares[region] / sampleCount[region] / variance, 1.0,
                5.0 * std::sqrt(2.0 / sampleCount[region]));
    EXPECT_NEAR(sum[region] / sampleCount[region], 0.0,
                5.0 * std::sqrt(variance / sampleCount[region]));
  }
}

TEST_F(WaterDeviceTest, ConservesEnergyAndConvergesWhenHalvingTheStep) {
  ASSERT_NO_FATAL_FAILURE(
      LoadShaders({Count, List, Mutual, ComputeForce, Drift, Kick}));
  const auto initial = ice(random(), 250.0);
  std::array<double, 2> errors{};
  for (unsigned run = 0; run < errors.size(); ++run) {
    const float dt = run == 0 ? 10.0f : 5.0f;
    SCOPED_TRACE(dt);
    Simulation simulation(*this, initial, uniformGrid(2500), dt, 0.0f, 1);
    const double base = simulation.TotalEnergyPerParticle();
    for (unsigned i = 0; i < 40; ++i) {
      simulation.Advance(unsigned(100 / dt));
      const double energy = simulation.TotalEnergyPerParticle();
      ASSERT_TRUE(std::isfinite(energy));
      errors[run] = std::max(errors[run], std::abs(energy - base));
    }
  }
  EXPECT_LT(errors[0], 0.02);
  EXPECT_GT(errors[0], 3.0 * errors[1]);
}

TEST_F(WaterDeviceTest, ReachesBothTargetsAfterCoolingTheBath) {
  ASSERT_NO_FATAL_FAILURE(
      LoadShaders({Count, List, Mutual, ComputeForce, Drift, Kick}));
  Simulation simulation(*this, ice(random(), 0.0), uniformGrid(2500), 10.0f,
                        0.01f, 7);
  for (const uint32_t kelvin : {250u, 150u}) {
    SCOPED_TRACE(kelvin);
    simulation.SetTemperature(uniformGrid(kelvin * 10));
    double settled = 0.0;
    for (unsigned i = 0; i < 60; ++i) {
      simulation.Advance(10);
      if (i >= 30)
        settled += simulation.KineticTemperature();
    }
    EXPECT_NEAR(settled / 30, kelvin, 0.02 * kelvin);
  }
}

TEST_F(WaterDeviceTest, MeltsOnlyTheHeatedHalfOfTheIceBlock) {
  ASSERT_NO_FATAL_FAILURE(LoadShaders(
      {Count, List, Mutual, ComputeForce, Drift, Kick, Order, Fraction}));
  const auto initial = ice(random(), 250.0);
  struct Measure {
    State state;
    Forces orders;
    std::vector<FractionRow> fractions;
  };
  const auto measure = [&](Simulation &simulation) {
    auto [orders, fractions] = simulation.ReadOrderAndLiquid();
    const auto state = simulation.ReadState();
    compare(fractions, LiquidCells(state, orders));
    return Measure{state, std::move(orders), std::move(fractions)};
  };
  Simulation control(*this, initial, uniformGrid(2500), 10.0f, 0.01f, 11);
  Simulation heated(*this, initial, uniformGrid(2500), 10.0f, 0.01f, 11);
  ASSERT_EQ(measure(control).state, measure(heated).state);
  control.Advance(1000);
  heated.Advance(1000);
  ASSERT_EQ(measure(control).state, measure(heated).state);
  auto grid = uniformGrid(2500);
  for (size_t i = 0; i < grid.size(); ++i)
    if (i % gridSide < 4)
      grid[i] = 4500;
  heated.SetTemperature(grid);
  control.Advance(2000);
  heated.Advance(2000);
  const Measure cold = measure(control), hot = measure(heated);

  const auto meanOrder = [](const Measure &m, const auto &contains) {
    double sum = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < m.state.size(); ++i)
      if (contains(m.state[i][0])) {
        sum += m.orders[i][0];
        ++count;
      }
    return sum / count;
  };
  const auto share = [](const Measure &m, const auto &contains) {
    size_t population = 0, liquid = 0;
    std::vector<uint32_t> fractions;
    for (size_t i = 0; i < m.fractions.size(); ++i) {
      const auto &r = m.fractions[i];
      if (contains(i % gridSide) && r[1] >= 10) {
        fractions.push_back(r[0]);
        population += r[1];
        liquid += r[2];
      }
    }
    return std::pair{double(liquid) / population, fractions};
  };
  const auto hotHalf = [](auto x) { return x < 4; };
  const auto farHalf = [](auto x) { return x >= 5; };
  const auto [hotShare, hotFractions] = share(hot, hotHalf);
  EXPECT_GT(meanOrder(cold, [](float) { return true; }), 0.88);
  const auto coldLiquid =
      std::count_if(cold.orders.begin(), cold.orders.end(),
                    [](const auto &q) { return q[0] < liquidOrder; });
  EXPECT_LT(double(coldLiquid) / particleCount, 0.2);
  EXPECT_LT(meanOrder(hot, [](float x) { return x < 0.5 * box[0]; }), 0.75);
  EXPECT_GT(hotShare, 0.5);
  EXPECT_GT(hotShare, share(cold, hotHalf).first + 0.4);
  ASSERT_FALSE(hotFractions.empty());
  auto sorted = hotFractions;
  std::sort(sorted.begin(), sorted.end());
  EXPECT_GT((sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) / 2.0,
            500.0);
  const auto hotCells = std::count_if(sorted.begin(), sorted.end(),
                                      [](uint32_t f) { return f > 300; });
  EXPECT_GT(double(hotCells) / sorted.size(), 0.95);
  EXPECT_LT(share(hot, farHalf).first, share(cold, farHalf).first + 0.1);
  EXPECT_GT(meanOrder(hot, [](float x) { return x >= 0.5 * box[0]; }), 0.85);
}

} // namespace
} // namespace udoncl::testing
