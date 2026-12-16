#ifndef UDONCL_TESTS_NATIVE_WATERDEVICEREFERENCE_H
#define UDONCL_TESTS_NATIVE_WATERDEVICEREFERENCE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

namespace udoncl::testing::water {

constexpr size_t particleCount = 4096, neighbors = 16, gridSide = 8;
constexpr size_t cellCount = gridSide * gridSide * gridSide;
constexpr uint32_t empty = 0xffffffffu;
constexpr std::array<double, 3> box{108.0, 112.0, 72.0};
constexpr std::array<float, 4> bands{18.5625f, 20.75f, 22.875f, 25.0f};
constexpr double mass = 18.015, kcal = 4.184e-4, kb = 0.0019872041;
constexpr double sigma = 2.3925, cutoff = 1.8 * sigma, interactionR2 = 18.375;
constexpr double epsilon = 6.189, energyScale = 7.049556277 * epsilon;
constexpr double pairRepulsion = 0.6022245584, angleScale = 23.15 * epsilon;
constexpr float liquidOrder = 0.8f, orderR2 = 10.25f;

using Vec = std::array<double, 3>;
using Particle = std::array<float, 8>;
using Force = std::array<float, 4>;
using Grid = std::array<uint32_t, cellCount>;
using State = std::vector<Particle>;
using Forces = std::vector<Force>;
using NeighborList = std::vector<std::array<uint32_t, neighbors>>;
using NeighborCounts = std::vector<std::array<uint32_t, 4>>;

inline Vec operator+(Vec a, Vec b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
inline Vec operator-(Vec a, Vec b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline Vec operator*(double scale, Vec a) {
  return {scale * a[0], scale * a[1], scale * a[2]};
}
inline double dot(Vec a, Vec b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline Vec position(const Particle &p) { return {p[0], p[1], p[2]}; }
inline Vec velocity(const Particle &p) { return {p[4], p[5], p[6]}; }
inline Particle pack(Vec p, Vec v) {
  return {float(p[0]), float(p[1]), float(p[2]), 0.0f,
          float(v[0]), float(v[1]), float(v[2]), 0.0f};
}

inline std::vector<Vec> lattice() {
  // Orthorhombic ice Ih at 0.98 g/cm³, filled horizontally bilayer by bilayer.
  constexpr unsigned nx = 11, nz = 7;
  constexpr double volume = mass / (0.98 * 6.02214076e23 * 1e-24);
  const double a = std::cbrt(8 * volume / std::sqrt(8.0));
  const Vec extent{a, a * std::sqrt(8.0 / 3.0), a * std::sqrt(3.0)};
  constexpr Vec basis[] = {{1.0 / 3, 2.0 / 3, 0},
                           {2.0 / 3, 1.0 / 3, 0.5},
                           {1.0 / 3, 2.0 / 3, 0.375},
                           {2.0 / 3, 1.0 / 3, 0.875}};
  std::vector<Vec> cell;
  for (const auto &[u, v, w] : basis)
    for (int m = -2; m <= 2; ++m)
      for (int n = -2; n <= 2; ++n) {
        const double x = (u + m) * a - (v + n) * a * 0.5;
        const double z = (v + n) * extent[2] * 0.5;
        if (x >= -1e-9 && x < extent[0] - 1e-9 && z >= -1e-9 &&
            z < extent[2] - 1e-9)
          cell.push_back({x, w * extent[1], z});
      }
  std::vector<Vec> sites;
  for (unsigned y = 0; sites.size() < particleCount; ++y)
    for (unsigned z = 0; z < nz; ++z)
      for (unsigned x = 0; x < nx; ++x)
        for (const auto &p : cell)
          sites.push_back(p + Vec{x * extent[0], y * extent[1], z * extent[2]});
  auto key = [](const Vec &p) {
    return std::tuple{std::round(1e6 * p[1]), p[2], p[0]};
  };
  std::sort(sites.begin(), sites.end(),
            [&](Vec a, Vec b) { return key(a) < key(b); });
  sites.resize(particleCount);
  Vec lo = sites.front(), hi = sites.front();
  for (const auto &p : sites)
    for (unsigned axis = 0; axis < 3; ++axis) {
      lo[axis] = std::min(lo[axis], p[axis]);
      hi[axis] = std::max(hi[axis], p[axis]);
    }
  const Vec offset{0.5 * (box[0] - hi[0] - lo[0]), 1.0 - lo[1],
                   0.5 * (box[2] - hi[2] - lo[2])};
  for (auto &p : sites)
    p = p + offset;
  return sites;
}

inline State ice(std::mt19937_64 &rng, double kelvin, double noise = 0.0,
                 double scale = 1.0) {
  auto sites = lattice();
  std::normal_distribution<double> normal;
  std::vector<Vec> velocities(sites.size());
  Vec mean{};
  for (auto &v : velocities) {
    v = std::sqrt(kb * kelvin * kcal / mass) *
        Vec{normal(rng), normal(rng), normal(rng)};
    mean = mean + v;
  }
  mean = (1.0 / sites.size()) * mean;
  const Vec center{0.5 * box[0], 0, 0.5 * box[2]};
  State result;
  for (size_t i = 0; i < sites.size(); ++i) {
    auto p = center + scale * (sites[i] - center);
    for (unsigned axis = 0; axis < 3; ++axis)
      p[axis] =
          std::clamp(p[axis] + noise * normal(rng), 0.01, box[axis] - 0.01);
    result.push_back(pack(p, velocities[i] - mean));
  }
  return result;
}

inline float squaredDistance(const Particle &a, const Particle &b) {
  const float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
  return (x * x + y * y) + z * z;
}

struct NeighborReference {
  NeighborCounts counts;
  NeighborList list, mutual;
};

inline NeighborReference findNeighbors(const State &state) {
  NeighborReference reference{NeighborCounts(state.size()),
                              NeighborList(state.size()),
                              NeighborList(state.size())};
  for (size_t i = 0; i < state.size(); ++i) {
    std::array<std::vector<uint32_t>, bands.size()> candidates;
    for (uint32_t j = 0; j < state.size(); ++j) {
      if (i == j)
        continue;
      const float distance = squaredDistance(state[i], state[j]);
      const auto band = std::upper_bound(bands.begin(), bands.end(), distance);
      if (band != bands.end())
        candidates[band - bands.begin()].push_back(j);
    }
    auto &output = reference.list[i];
    output.fill(empty);
    size_t slot = 0;
    for (size_t band = 0; band < bands.size(); ++band) {
      reference.counts[i][band] = uint32_t(candidates[band].size());
      const size_t copy = std::min(neighbors - slot, candidates[band].size());
      std::copy_n(candidates[band].begin(), copy, output.begin() + slot);
      slot += copy;
    }
  }
  for (uint32_t i = 0; i < state.size(); ++i) {
    reference.mutual[i].fill(empty);
    for (size_t slot = 0; slot < neighbors; ++slot) {
      const auto j = reference.list[i][slot];
      if (j < state.size() &&
          std::find(reference.list[j].begin(), reference.list[j].end(), i) !=
              reference.list[j].end())
        reference.mutual[i][slot] = j;
    }
  }
  return reference;
}

inline Forces forces(const State &state, const NeighborList &mutual) {
  std::vector<Vec> net(state.size());
  std::vector<double> energy(state.size());
  const auto radial = [](double r, double scale) {
    const double gap = r - cutoff;
    const double value = std::exp(scale * sigma / gap);
    return std::pair{value, -scale * sigma * value / (gap * gap)};
  };
  for (size_t i = 0; i < state.size(); ++i) {
    struct Leg {
      uint32_t neighbor;
      Vec vector;
      double length;
    };
    std::vector<Leg> legs;
    for (const uint32_t j : mutual[i]) {
      if (j >= state.size())
        continue;
      const Vec d = position(state[j]) - position(state[i]);
      const double r2 = dot(d, d);
      if (r2 >= interactionR2)
        continue;
      const double r = std::sqrt(r2);
      legs.push_back({j, d, r});
      const auto [value, derivative] = radial(r, 1.0);
      const double repulsion = pairRepulsion * std::pow(sigma / r, 4);
      const double potential = energyScale * (repulsion - 1.0);
      const double dPotential = -4.0 * energyScale * repulsion / r;
      energy[i] += 0.5 * potential * value;
      net[i] = net[i] + ((dPotential * value + potential * derivative) / r) * d;
    }
    for (size_t a = 0; a < legs.size(); ++a)
      for (size_t b = a + 1; b < legs.size(); ++b) {
        const auto &[j, u, ru] = legs[a];
        const auto &[k, w, rw] = legs[b];
        const auto [hu, dhu] = radial(ru, 1.2);
        const auto [hw, dhw] = radial(rw, 1.2);
        const double inverse = 1.0 / (ru * rw);
        const double cosine = dot(u, w) * inverse;
        const double angle = cosine + 1.0 / 3.0;
        const double angular = 2.0 * angleScale * angle * hu * hw;
        const double radialScale = angleScale * angle * angle;
        const Vec gradU = angular * (inverse * w - (cosine / (ru * ru)) * u) +
                          (radialScale * dhu * hw / ru) * u;
        const Vec gradW = angular * (inverse * u - (cosine / (rw * rw)) * w) +
                          (radialScale * hu * dhw / rw) * w;
        energy[i] += radialScale * hu * hw;
        net[i] = net[i] + gradU + gradW;
        net[j] = net[j] - gradU;
        net[k] = net[k] - gradW;
      }
  }
  Forces result(state.size());
  for (size_t i = 0; i < state.size(); ++i)
    result[i] = {float(net[i][0]), float(net[i][1]), float(net[i][2]),
                 float(energy[i])};
  return result;
}

inline unsigned cell(const Particle &p) {
  const auto index = [](float p, double extent) {
    return unsigned(std::clamp(p * (float(gridSide) / float(extent)), 0.0f,
                               float(gridSide - 1)));
  };
  return index(p[0], box[0]) +
         gridSide * (index(p[1], box[1]) + gridSide * index(p[2], box[2]));
}

inline Grid uniformGrid(uint32_t decikelvin) {
  Grid grid;
  grid.fill(decikelvin);
  return grid;
}

inline Vec accelerate(const Particle &p, const Force &force, const Grid &grid,
                      double gravity) {
  Vec a = (kcal / mass) * Vec{force[0], force[1], force[2]};
  const double wetting =
      std::clamp((double(grid[cell(p)]) - 2500.0) / 500.0, 0.0, 1.0);
  a[1] -= (kcal / mass) * wetting * std::max(0.0, 1.0 - p[1] / 8.0) + gravity;
  return a;
}

inline Particle drift(const Particle &p, const Force &force, const Grid &grid,
                      double dt, double gravity) {
  Vec v = velocity(p) + (0.5 * dt) * accelerate(p, force, grid, gravity);
  Vec x = position(p) + dt * v;
  for (unsigned axis = 0; axis < 3; ++axis) {
    if (x[axis] < 0.0 || x[axis] > box[axis]) {
      x[axis] = x[axis] < 0.0 ? -x[axis] : 2.0 * box[axis] - x[axis];
      v[axis] = -v[axis];
    }
  }
  return pack(x, v);
}

inline uint32_t pcg(uint32_t value) {
  const uint32_t state = value * 747796405u + 2891336453u;
  const uint32_t word = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u;
  return (word >> 22) ^ word;
}

inline Particle kick(const Particle &p, const Force &force, const Grid &grid,
                     double dt, double gravity, double friction, uint32_t step,
                     uint32_t seed, uint32_t particle) {
  const uint32_t key = pcg(seed ^ pcg(step)) + 4 * particle;
  const auto uniform = [](uint32_t bits) {
    return ((bits >> 8) + 1) * 0x1p-24;
  };
  const double angle = 6.28318530717958647692 * uniform(pcg(key + 1));
  const double angle2 = 6.28318530717958647692 * uniform(pcg(key + 3));
  const double r = std::sqrt(-2 * std::log(uniform(pcg(key))));
  const double r2 = std::sqrt(-2 * std::log(uniform(pcg(key + 2))));
  const double decay = std::exp(-friction * dt);
  const double variance =
      (1.0 - decay * decay) * kb * (grid[cell(p)] * 0.1) * kcal / mass;
  const Vec v = velocity(p) + (0.5 * dt) * accelerate(p, force, grid, gravity);
  return pack(position(p),
              decay * v + std::sqrt(variance) * Vec{r * std::cos(angle),
                                                    r * std::sin(angle),
                                                    r2 * std::cos(angle2)});
}

inline Force order(const State &state, const NeighborList &list, size_t i) {
  std::vector<std::pair<float, uint32_t>> near;
  for (const auto j : list[i]) {
    if (j < state.size()) {
      const float r2 = squaredDistance(state[j], state[i]);
      if (r2 < orderR2)
        near.emplace_back(r2, j);
    }
  }
  std::sort(near.begin(), near.end());
  near.resize(std::min(near.size(), size_t(4)));
  const size_t pairs = near.size() * (near.empty() ? 0 : near.size() - 1) / 2;
  double error = 0;
  for (size_t a = 0; a < near.size(); ++a)
    for (size_t b = a + 1; b < near.size(); ++b) {
      const Vec u = position(state[near[a].second]) - position(state[i]);
      const Vec w = position(state[near[b].second]) - position(state[i]);
      const double cosine = dot(u, w) / std::sqrt(dot(u, u) * dot(w, w));
      error += (cosine + 1.0 / 3.0) * (cosine + 1.0 / 3.0);
    }
  return {pairs ? float(1.0 - 9.0 * error / (4.0 * pairs)) : 0.0f,
          float(near.size()), 0.0f, 0.0f};
}

} // namespace udoncl::testing::water

#endif
