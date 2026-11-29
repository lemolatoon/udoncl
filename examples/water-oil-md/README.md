# Water and oil molecular dynamics

The separate [Android prototype](prototype/README.md) tests graphics
compatibility for this standalone UdonCL example. This directory contains
the full particle simulation and its model tests. The pickup, network
coordination and final liquid renderer are separate integration work.

## Model

The box is 22 × 30 × 14 cm along X, Y and Z. Its length unit is 2.5 cm per
reduced Lennard–Jones diameter. The starting state has 160 water particles
below 160 oil particles, at rest on eight layers with about 29%
headspace. The deterministic jitter breaks lattice symmetry.

Water and oil have reduced masses of 1.55 and 0.90. Pairs interact through
`4(r⁻¹² − a r⁻⁶)` with `a = 1` for like particles and `a = 0.45` for unlike
particles, out to 2.5 diameters. The repulsive force is continued linearly
below 0.86 diameters to keep close contacts finite. A Langevin bath uses
temperature 0.60 and friction 1.50. Each kick and drift advances by 0.012
reduced time units, with a target exhibit clock of 180 substeps per second.
Position reflects at the six walls, retaining 70% of normal speed and all
tangential speed. A speed limit of 8 bounds the number of possible wall
crossings per substep.

The driver supplies local gravity `Rᵀg`, local negative origin acceleration
`−Rᵀa`, local angular velocity `ω` and local angular acceleration `α`.
Convert m/s² by 0.4, rad/s by 0.10 and rad/s² by 0.01, so upright gravity is
`(0, -3.924, 0)`. The kernel applies `Rᵀ(g − a) − α × r − ω × (ω × r) − 2ω × v`.
It limits the combined shake contribution to magnitude 42 while preserving
gravity. The eventual driver filters motion and uses zero origin and angular
input during the dock return.

## Build and binding

Build UdonCL first. From the repository root:

```powershell
cmake -S examples/water-oil-md -B build/water-oil-md-model -G Ninja -DUdonCL_DIR="$PWD/cmake"
cmake --build build/water-oil-md-model --target water-oil-md-unity-library
```

The import directory is
`build/water-oil-md-model/udoncl/water-oil-md-unity-library/artifact`.
The `water_oil_md` program generates `UdonclWaterOilMdBinding`. Use the
completion status and OpenCL result for each asynchronous export.

| Host export | Binding | Effect |
| --- | --- | --- |
| `initialize(seed, mixing)` | `StartInitialize` | Allocates buffers and builds a seeded state. |
| `reset(seed, mixing)` | `StartReset` | Rebuilds state and clears shake. |
| `set_motion(gx, gy, gz, ax, ay, az, wx, wy, wz, rx, ry, rz)` | `TrySetMotion` | Sets the four local vectors for subsequent steps. |
| `step_pairs(pairs)` | `StartStepPairs` | Advances 0 to 4 pairs of substeps. |
| `dispose()` | `TryDispose` | Releases simulation resources. |

Use `mixing = 0` with a fixed seed for a two-layer reset. A number up to
1000 permutes species between vertically paired sites to approximate a mixed
state while preserving both populations.

`GetParticlesTexture()` returns the same 640 × 1 RGBA32 float texture after
each pair of substeps. Particle `i` occupies texels `2i` and `2i+1`, holding
`(x, y, z, species)` and `(vx, vy, vz, 0)`. Species 0 is water and 1 is oil.
Each substep has one all-pairs kick draw and one drift draw. The host alternates
the same private and public state buffers at the four fixed dispatch sites.

## Model checks

On Linux or WSL with a C++ compiler:

```sh
c++ -O3 -std=c++17 -ffp-contract=off examples/water-oil-md/tests/model.cpp \
  -o build/water-oil-md-model/model-test
build/water-oil-md-model/model-test
```

The native fixture compares frame forces to analytical cases, checks pair
forces by differentiating the potential, and exercises wall collisions, reset,
population conservation, slosh and separation. It samples the fraction of
unlike neighbors within 1.65 diameters and compares the two species' height
distributions. It executes the Device source with a CPU work-item index for
testing. The exhibit runtime dispatches the kernels through UdonCL.

The two-second fixture raised the unlike-neighbor fraction from 7.90% to a
14.40% peak. It was 11.81% at docking and 11.84% at the first check three
seconds after docking. At that check, the 25th-percentile oil particle was
1.41 diameters above the 75th-percentile water particle. GCC and Clang
produced the same reported measurements for this trace.

With the [prototype's GLES dependencies](prototype/README.md#run-the-software-gles-31-check):

```sh
LIBGL_ALWAYS_SOFTWARE=1 MESA_GLES_VERSION_OVERRIDE=3.1 python3 \
  examples/water-oil-md/tests/gles_model.py \
  build/water-oil-md-model/udoncl/water-oil-md-unity-library/artifact \
  build/water-oil-md-model/gles
```

This translates the generated kick and drift passes and compares two substeps
with an independent scalar reference for translation, rotation start and stop,
stationary tilt and capped shake. A particle starts near a wall to exercise
reflection in every case. On Mesa llvmpipe GLES 3.1 the largest error was
`2.56e-6` across the five cases.

## Quest acceptance

Use the [isolated probe scene](prototype/README.md#wire-an-isolated-unity-scene)
first, with Unity 2022.3.22f1, the matching Worlds SDK and the Android target
set to OpenGLES3. Keep the Editor and SDK build logs for the generated target
5.0 kernel and transfer passes. Run the SDK's Android Build & Test procedure
locally and capture the probe's upload, dispatch and readback log plus the
liquid view from each eye. [VRChat Android Build & Test](https://creators.vrchat.com/platforms/android/build-test-mobile/)

After the full model and renderer are available in an isolated candidate,
compare exhibit-off and exhibit-on captures on the same Quest device. Hold
scene, view path, refresh rate and render scale fixed. Compare resting and
shaken periods. Report sample counts and the 95th-percentile additional
GPU frame time.
Record the pickup/return in desktop ClientSim and use the clients to test reset,
late joining and ownership handoff. Software GLES timings are host diagnostics.
