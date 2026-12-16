#ifndef UDONCL_MD_CRYSTAL_REFERENCE_H
#define UDONCL_MD_CRYSTAL_REFERENCE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>

namespace md_crystal {

constexpr unsigned particles = 32, stride = 8, words = particles * stride;
using State = std::array<float, words>;

inline double minimumImage(double x, double box) {
  return x - box * std::round(x / box);
}

inline State initialState(float &box) {
  State state{};
  constexpr float lattice = 1.587401052f;
  box = 2 * lattice;
  const float basis[4][3] = {
      {0, 0, 0}, {0, .5f, .5f}, {.5f, 0, .5f}, {.5f, .5f, 0}};
  unsigned i = 0;
  double momentum[3]{};
  for (unsigned iz = 0; iz < 2; ++iz)
    for (unsigned iy = 0; iy < 2; ++iy)
      for (unsigned ix = 0; ix < 2; ++ix)
        for (auto &b : basis) {
          state[stride * i] = (ix + b[0]) * lattice;
          state[stride * i + 1] = (iy + b[1] + .25f) * lattice;
          state[stride * i + 2] = (iz + b[2]) * lattice;
          state[stride * i + 4] = .012f * std::sin(float(i));
          state[stride * i + 5] = .012f * std::cos(float(i));
          state[stride * i + 6] = .012f * std::sin(float(i) * 1.618f);
          for (unsigned a = 0; a < 3; ++a)
            momentum[a] += state[stride * i + 4 + a];
          ++i;
        }
  for (i = 0; i < particles; ++i)
    for (unsigned a = 0; a < 3; ++a)
      state[stride * i + 4 + a] -= float(momentum[a] / particles);
  return state;
}
inline double energy(const State &s, double box) {
  constexpr double rc = 1.5, ic2 = 1 / (rc * rc), ic6 = ic2 * ic2 * ic2,
                   vc = 4 * (ic6 * ic6 - ic6),
                   fc = 24 * (2 * ic6 * ic6 - ic6) / rc;
  double e = 0;
  for (unsigned i = 0; i < particles; ++i) {
    for (unsigned a = 0; a < 3; ++a)
      e += .5 * double(s[stride * i + 4 + a]) * s[stride * i + 4 + a];
    for (unsigned j = i + 1; j < particles; ++j) {
      double r2 = 0;
      for (unsigned a = 0; a < 3; ++a) {
        double d =
            minimumImage(double(s[stride * i + a]) - s[stride * j + a], box);
        r2 += d * d;
      }
      double r = std::sqrt(r2);
      if (r < rc) {
        double q = 1 / r2, q6 = q * q * q;
        e += 4 * (q6 * q6 - q6) - vc + (r - rc) * fc;
      }
    }
  }
  return e;
}
inline std::array<double, 3> momentum(const State &s) {
  std::array<double, 3> p{};
  for (unsigned i = 0; i < particles; ++i)
    for (unsigned a = 0; a < 3; ++a)
      p[a] += s[stride * i + 4 + a];
  return p;
}
inline double temperature(const State &s) {
  double k = 0;
  for (unsigned i = 0; i < particles; ++i)
    for (unsigned a = 0; a < 3; ++a)
      k += .5 * double(s[stride * i + 4 + a]) * s[stride * i + 4 + a];
  return 2 * k / (3 * particles - 3);
}
inline double meanY(const State &s) {
  double y = 0;
  for (unsigned i = 0; i < particles; ++i)
    y += s[stride * i + 1];
  return y / particles;
}
inline double associatedLegendre6(unsigned m, double x) {
  double pmm = 1;
  if (m) {
    double root = std::sqrt(std::max(0.0, 1 - x * x)), factor = 1;
    for (unsigned k = 1; k <= m; ++k) {
      pmm *= -factor * root;
      factor += 2;
    }
  }
  if (m == 6)
    return pmm;
  double pm1 = x * (2 * m + 1) * pmm;
  if (m == 5)
    return pm1;
  double previous = pmm, current = pm1;
  for (unsigned l = m + 2; l <= 6; ++l) {
    double next =
        ((2 * l - 1) * x * current - (l + m - 1) * previous) / (l - m);
    previous = current;
    current = next;
  }
  return current;
}
inline double bondOrder6(const State &s, double box) {
  std::array<std::complex<double>, 7> q{};
  unsigned bonds = 0;
  constexpr double pi = 3.14159265358979323846;
  for (unsigned i = 0; i < particles; ++i)
    for (unsigned j = i + 1; j < particles; ++j) {
      double d[3], r2 = 0;
      for (unsigned a = 0; a < 3; ++a) {
        d[a] = minimumImage(double(s[stride * j + a]) - s[stride * i + a], box);
        r2 += d[a] * d[a];
      }
      if (r2 >= 1.4 * 1.4)
        continue;
      double r = std::sqrt(r2), phi = std::atan2(d[1], d[0]), x = d[2] / r;
      for (unsigned m = 0; m <= 6; ++m) {
        double ratio = 1;
        for (unsigned k = 6 - m + 1; k <= 6 + m; ++k)
          ratio /= k;
        double norm = std::sqrt(13 / (4 * pi) * ratio);
        q[m] +=
            norm * associatedLegendre6(m, x) * std::polar(1.0, double(m) * phi);
      }
      ++bonds;
    }
  if (!bonds)
    return 0;
  double sum = std::norm(q[0]);
  for (unsigned m = 1; m <= 6; ++m)
    sum += 2 * std::norm(q[m]);
  return std::sqrt(4 * pi / 13 * sum) / bonds;
}
inline const char *phaseName(double t, double q6) {
  if (t < .12 && q6 > .42)
    return "ice";
  if (t > .35 || q6 < .25)
    return "liquid";
  return "melting";
}
inline double localKinetic(const State &s, float cx, float cy, float cz,
                           bool near, float radius) {
  double k = 0;
  unsigned n = 0;
  for (unsigned i = 0; i < particles; ++i) {
    double r2 = 0;
    float c[3] = {cx, cy, cz};
    for (unsigned a = 0; a < 3; ++a) {
      double d = s[stride * i + a] - c[a];
      r2 += d * d;
    }
    if ((r2 < radius * radius) != near)
      continue;
    for (unsigned a = 0; a < 3; ++a)
      k += .5 * double(s[stride * i + 4 + a]) * s[stride * i + 4 + a];
    ++n;
  }
  return n ? k / n : 0;
}

} // namespace md_crystal

#endif
