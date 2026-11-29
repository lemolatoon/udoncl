#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

// Execute the same per-word Device source with a CPU test work-item index.
// Host production code dispatches the OpenCL kernels through UdonCL.
static unsigned work_item;
static unsigned get_global_id(unsigned) { return work_item; }
#define __kernel
#define __global
#include "../device.cl"
#undef __global
#undef __kernel
#include "../initial_state.h"

using State = std::array<float, WO_STATE_WORDS>;
using Velocity = std::array<float, WO_KICK_WORDS>;
struct WoVector {
  float x, y, z;
};

static WoVector wo_add(WoVector a, WoVector b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}

static WoVector wo_scale(WoVector a, float scale) {
  return {a.x * scale, a.y * scale, a.z * scale};
}

static float wo_norm_squared(WoVector a) {
  return a.x * a.x + a.y * a.y + a.z * a.z;
}

static WoVector wo_frame(WoVector r, WoVector v, WoVector g, WoVector a,
                         WoVector w, WoVector alpha) {
  WoVector frame;
  wo_frame_acceleration(r.x, r.y, r.z, v.x, v.y, v.z, g.x, g.y, g.z, a.x, a.y,
                        a.z, w.x, w.y, w.z, alpha.x, alpha.y, alpha.z, &frame.x,
                        &frame.y, &frame.z);
  return frame;
}

constexpr float pi = 3.14159265358979323846f;
constexpr wo_word seed = 7748u;
constexpr WoVector upright = {0.0f, -WO_UPRIGHT_GRAVITY, 0.0f};
constexpr WoVector still = {};

static void require(bool expected, const char *message) {
  if (!expected) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

static void near(float actual, double expected, const char *message,
                 float tolerance = 0.00001f) {
  if (!(std::abs(actual - expected) <= tolerance)) {
    std::cerr << message << ": got " << actual << ", expected " << expected
              << '\n';
    std::exit(1);
  }
}

static void near_vector(WoVector actual, double x, double y, double z,
                        const char *message) {
  near(actual.x, x, message);
  near(actual.y, y, message);
  near(actual.z, z, message);
}

static void check_frame() {
  const WoVector r = {1.0f, 2.0f, 3.0f};
  const WoVector velocity = {0.75f, -0.5f, 3.0f};
  near_vector(wo_frame(r, velocity, upright, {-1.5f, 2.0f, 3.0f}, still, still),
              -1.5, upright.y + 2.0, 3.0, "pure translation");
  near_vector(wo_frame(r, velocity, upright, still, still, {0.0f, 0.0f, 2.0f}),
              4.0, upright.y - 2.0, 0.0, "starting positive rotation");
  near_vector(wo_frame(r, velocity, upright, still, still, {0.0f, 0.0f, -2.0f}),
              -4.0, upright.y + 2.0, 0.0, "stopping positive rotation");
  near_vector(wo_frame(r, velocity, upright, still, {0.0f, 0.0f, 2.0f}, still),
              2.0, upright.y + 5.0, 0.0, "centrifugal and Coriolis terms");
  WoVector tilt = {upright.y * 0.5f, upright.y * std::sqrt(0.75f), 0.0f};
  WoVector tilted = wo_frame(r, velocity, tilt, still, still, still);
  near_vector(tilted, tilt.x, tilt.y, 0.0, "stationary tilt");
  near(wo_norm_squared(tilted), upright.y * upright.y, "tilted gravity norm");
  near_vector(
      wo_frame(r, velocity, upright, {100.0f, 0.0f, 0.0f}, still, still),
      WO_SHAKE_LIMIT, upright.y, 0.0, "shake cap excludes gravity");
}

static void check_pair_and_wall() {
  auto energy = [](double distance, double attraction) {
    double r6 = std::pow(distance, -6);
    return 4.0 * (r6 * r6 - attraction * r6);
  };
  for (float attraction : {1.0f, WO_UNLIKE_ATTRACTION}) {
    for (double distance : {0.92, 1.15, 1.70, 2.35}) {
      constexpr double h = 0.000001;
      double derivative = (energy(distance + h, attraction) -
                           energy(distance - h, attraction)) /
                          (2.0 * h);
      double coefficient = wo_pair_coefficient(distance * distance, attraction);
      near(coefficient * distance, -derivative, "Lennard–Jones force",
           0.00025f);
      double water = coefficient * distance / WO_WATER_MASS;
      double oil = -coefficient * distance / WO_OIL_MASS;
      near(water * WO_WATER_MASS + oil * WO_OIL_MASS, 0.0,
           "internal pair momentum");
    }
  }
  require(wo_pair_coefficient(0.0f, 1.0f) ==
              wo_pair_coefficient(WO_CORE_SQUARED, 1.0f),
          "close-contact repulsion must stay finite and continuous");
  require(wo_pair_coefficient(1.5f * 1.5f, 1.0f) <
              wo_pair_coefficient(1.5f * 1.5f, WO_UNLIKE_ATTRACTION),
          "like particles must attract more strongly");

  State initial{}, reflected{};
  Velocity impulse{};
  const float wall = WO_HALF_X - WO_WALL_INSET;
  initial[0] = wall - 0.01f;
  initial[3] = 1.0f;
  impulse[0] = 6.0f;
  impulse[1] = 1.0f;
  impulse[2] = -2.0f;
  for (work_item = 0; work_item < 8; ++work_item)
    water_oil_drift(initial.data(), impulse.data(), reflected.data());
  near(reflected[0], wall + 0.01 - 6.0 * WO_DT, "reflected position");
  near(reflected[1], WO_DT, "tangential position");
  near(reflected[2], -2.0 * WO_DT, "tangential position");
  near(reflected[3], 1.0, "species after reflection");
  near(reflected[4], -6.0 * WO_WALL_RESTITUTION, "normal velocity");
  near(reflected[5], 1.0, "tangential velocity");
  near(reflected[6], -2.0, "tangential velocity");
  float left = -wall + 0.01f;
  float speed = -6.0f;
  wo_reflect(&left, &speed, wall);
  near(left, -reflected[0], "opposite wall symmetry");
  near(speed, -reflected[4], "opposite wall speed");
}

struct Measurements {
  std::array<float, WO_SPECIES_COUNT> water{};
  std::array<float, WO_SPECIES_COUNT> oil{};
  float unlike_neighbors = 0.0f;
  float height_gap = 0.0f;
  float center_x = 0.0f;
};

static Measurements measure(const State &state) {
  Measurements result;
  int water = 0, oil = 0, neighbors = 0, unlike = 0;
  for (unsigned i = 0; i < WO_PARTICLES; ++i) {
    const float *p = &state[8u * i];
    require(std::abs(p[0]) <= WO_HALF_X - WO_WALL_INSET &&
                std::abs(p[1]) <= WO_HALF_Y - WO_WALL_INSET &&
                std::abs(p[2]) <= WO_HALF_Z - WO_WALL_INSET,
            "particle escaped closed box or is non-finite");
    require(wo_norm_squared({p[4], p[5], p[6]}) <=
                WO_SPEED_LIMIT * WO_SPEED_LIMIT + 0.0001f,
            "particle speed exceeds cap or is non-finite");
    require(p[3] == 0.0f || p[3] == 1.0f, "invalid species");
    if (p[3] == 0.0f) {
      require(water < result.water.size(), "too many water particles");
      result.water[water++] = p[1];
      result.height_gap -= p[1];
    } else {
      require(oil < result.oil.size(), "too many oil particles");
      result.oil[oil++] = p[1];
      result.height_gap += p[1];
    }
    result.center_x += p[0];
    for (unsigned j = 0; j < i; ++j) {
      const float *q = &state[8u * j];
      if (wo_norm_squared({p[0] - q[0], p[1] - q[1], p[2] - q[2]}) <
          1.65f * 1.65f) {
        ++neighbors;
        unlike += p[3] != q[3];
      }
    }
  }
  require(water == WO_SPECIES_COUNT && oil == WO_SPECIES_COUNT,
          "populations must be conserved");
  require(neighbors != 0, "each measurement must have neighboring particles");
  result.height_gap /= WO_SPECIES_COUNT;
  result.center_x /= WO_PARTICLES;
  result.unlike_neighbors = static_cast<float>(unlike) / neighbors;
  std::sort(result.water.begin(), result.water.end());
  std::sort(result.oil.begin(), result.oil.end());
  return result;
}

static void advance(State &state, State &scratch, Velocity &velocity,
                    wo_word step, WoVector gravity, WoVector acceleration,
                    WoVector omega, WoVector alpha) {
  for (work_item = 0; work_item < WO_KICK_WORDS; ++work_item)
    water_oil_kick(state.data(), velocity.data(), gravity.x, gravity.y,
                   gravity.z, acceleration.x, acceleration.y, acceleration.z,
                   omega.x, omega.y, omega.z, alpha.x, alpha.y, alpha.z, step,
                   seed);
  for (work_item = 0; work_item < WO_STATE_WORDS; ++work_item)
    water_oil_drift(state.data(), velocity.data(), scratch.data());
  state.swap(scratch);
}

static float envelope(float time) {
  if (time <= 0.0f || time >= 2.0f)
    return 0.0f;
  float ramp = std::sin(pi * time * 0.5f);
  return ramp * ramp;
}

static float angle(float time) {
  return 2.55f * envelope(time) * std::sin(2.0f * pi * 2.44f * time + 2.70f);
}

static WoVector origin(float time) {
  float ramp = envelope(time);
  return {0.2482f * ramp * std::sin(2.0f * pi * 2.1f * time),
          0.1460f * ramp * std::sin(2.0f * pi * 1.9f * time + 0.75f),
          0.0730f * ramp * std::sin(2.0f * pi * 2.6f * time)};
}

static void advance_shake(State &state, State &scratch, Velocity &velocity,
                          wo_word step, float time) {
  constexpr float span = 0.002f;
  float previous = angle(time - span), current = angle(time);
  float next = angle(time + span);
  float angular_velocity = 0.10f * (next - previous) / (2.0f * span);
  float angular_acceleration =
      0.01f * (next - 2.0f * current + previous) / (span * span);
  WoVector world_acceleration =
      wo_scale(wo_add(wo_add(origin(time - span), origin(time + span)),
                      wo_scale(origin(time), -2.0f)),
               -0.40f / (span * span));
  float s = std::sin(current), c = std::cos(current);
  WoVector gravity = {s * upright.y, c * upright.y, 0.0f};
  WoVector acceleration = {c * world_acceleration.x + s * world_acceleration.y,
                           -s * world_acceleration.x + c * world_acceleration.y,
                           world_acceleration.z};
  advance(state, scratch, velocity, step, gravity, acceleration,
          {0.0f, 0.0f, angular_velocity}, {0.0f, 0.0f, angular_acceleration});
}

static void print(float seconds, const Measurements &sample) {
  std::cout << std::fixed << std::setprecision(4) << seconds
            << " s: unlike=" << sample.unlike_neighbors
            << " height_gap=" << sample.height_gap
            << " oil_q1=" << sample.oil[WO_SPECIES_COUNT / 4]
            << " water_q3=" << sample.water[3 * WO_SPECIES_COUNT / 4] << '\n';
}

static void check_dynamics() {
  State state{}, scratch{}, reset{};
  Velocity velocity{};
  wo_initial_state(state.data(), seed, 0);
  wo_initial_state(reset.data(), seed, 0);
  require(state == reset, "same generation seed must reset bit-for-bit");
  Measurements initial = measure(state);
  require(initial.height_gap > 4.0f, "reset begins with two distinct layers");
  const float headspace =
      (WO_HALF_Y - initial.oil.back() - 0.53f) / (2.0f * WO_HALF_Y);
  require(headspace >= 0.27f && headspace <= 0.33f,
          "reset should leave approximately 30% headspace");
  wo_initial_state(scratch.data(), seed, 1000);
  Measurements reconstructed = measure(scratch);
  require(reconstructed.unlike_neighbors > 0.40f,
          "mixed reconstruction should distribute both species across layers");
  require(measure(state).unlike_neighbors < 0.10f,
          "two-layer reset should have a narrow interface");
  print(0.0f, initial);

  float peak = initial.unlike_neighbors, smallest_gap = initial.height_gap;
  float recovery_time = 0.0f;
  const unsigned second = WO_SECONDS_TO_STEPS;
  Measurements docked{};
  Measurements recovered{};
  for (unsigned step = 0; step < 10u * second; ++step) {
    float time = static_cast<float>(step) / second;
    if (step < 2u * second)
      advance_shake(state, scratch, velocity, step, time);
    else
      advance(state, scratch, velocity, step, upright, still, still, still);
    if ((step + 1u) % (second / 12u) == 0) {
      Measurements sample = measure(state);
      if (step < 2u * second) {
        peak = std::max(peak, sample.unlike_neighbors);
        smallest_gap = std::min(smallest_gap, sample.height_gap);
      }
      if (step + 1u == 2u * second)
        docked = sample;
      if (step + 1u >= 5u * second && step + 1u <= 10u * second &&
          recovery_time == 0.0f &&
          sample.oil[WO_SPECIES_COUNT / 4] >
              sample.water[3 * WO_SPECIES_COUNT / 4] + 1.0f &&
          sample.unlike_neighbors < peak * 0.84f) {
        recovered = sample;
        recovery_time = static_cast<float>(step + 1u - 2u * second) / second;
      }
      if ((step + 1u) % (second / 2u) == 0)
        print(static_cast<float>(step + 1u) / second, sample);
    }
  }
  std::cout << "peak=" << peak << " dock=" << docked.unlike_neighbors
            << " smallest_gap=" << smallest_gap << " recovery=" << recovery_time
            << " s after docking" << '\n';
  require(peak > initial.unlike_neighbors + 0.055f,
          "shake should measurably mix unlike neighbors");
  require(docked.unlike_neighbors > initial.unlike_neighbors + 0.030f,
          "shake should leave a mixed state at docking");
  require(smallest_gap < initial.height_gap * 0.9f,
          "shake should disrupt the vertical distribution");
  require(recovery_time >= 3.0f && recovery_time <= 8.0f &&
              recovered.height_gap > 2.0f,
          "oil-rich top layer and water-rich bottom layer should reform");
  float before_tilt = measure(state).center_x;
  for (unsigned step = 0; step < 3u * second; ++step)
    advance(state, scratch, velocity, 10u * second + step,
            {upright.y * 0.5f, upright.y * std::sqrt(0.75f), 0.0f}, still,
            still, still);
  require(measure(state).center_x < before_tilt - 0.25f,
          "a stationary tilted box should slosh toward the lower side");
}

int main() {
  check_frame();
  check_pair_and_wall();
  check_dynamics();
}
