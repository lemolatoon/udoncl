# Water and oil molecular dynamics

The separate [Android prototype](prototype/README.md) tests graphics
compatibility for this standalone UdonCL example. This directory contains
the particle simulation, liquid renderer, pickup driver and standalone
validation fixtures.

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
gravity. The driver filters motion and uses zero origin and angular input
during the dock return.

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
| `refresh_field(measure_mixing)` | `StartRefreshField` | Rebuilds both density fields and, when requested, their mixing summary. |
| `dispose()` | `TryDispose` | Releases simulation resources. |

Use `mixing = 0` with a fixed seed for a two-layer reset. A number up to
1000 permutes species between vertically paired sites to approximate a mixed
state while preserving both populations.

`GetParticlesTexture()` returns the same RGBA32 float texture after each pair
of substeps. Its first 640 texels hold particle state. Particle `i` occupies
texels `2i` and `2i+1`, holding
`(x, y, z, species)` and `(vx, vy, vz, 0)`. Species 0 is water and 1 is oil.
Each substep has one all-pairs kick draw and one drift draw. The host alternates
the same private and public state buffers at the four fixed dispatch sites.

`GetDensityFieldTexture()` returns a 1536 × 1 RGBA32 float atlas representing
12 × 16 × 8 samples of the liquid volume. The R and G lanes hold the separate
water and oil densities. The display interpolates the atlas and ray integrates
it in box coordinates. The owner asks a GPU reduction for density overlap and
species height gap, then reads four words using `StartReadMixingSummary`.
At the default cadence, the driver requests the field at 15 Hz and the mixing
summary about twice per second.

## Isolated Unity setup

1. Import the artifact into the isolated Worlds SDK project, then copy the
   companion sources under [`unity/`](unity) into that copy's Assets folder.
   Keep the two liquid shader files in the same folder.
2. Build the provisional fixture with `WaterOilExhibit`, `VRCPickup`,
   `VRCObjectSync` and a Rigidbody on the pickup root. Assign an ordinary box
   collider sized for the container. Place its dock transform outside that
   hierarchy and start the root at the dock.
3. Add an unscaled moving visual child with zero local position and rotation.
   Keep the liquid proxy and the clear vessel under this child. The proxy
   uses Unity's centered cube mesh, no collider, scale 0.22 × 0.30 × 0.14 m
   and a dedicated material using **UdonCL/Water and Oil Liquid**. Store the
   generated binding prefab under the scene's exhibit root.
4. Assign the binding, pickup, object sync, Rigidbody, dock, moving visual
   child, proxy renderer and its material to the driver. Add a separate
   interactable with `WaterOilReset` and assign the exhibit.

For an editor-assisted setup, copy the companion sources and their
`Editor` subfolder into a folder under `Assets`. Import the artifact first.
Select the dock anchor and run **Tools → udoncl → Assemble Water and Oil at
Selected Dock**. It creates the functional scene root, generated binding
instance, liquid proxy and reset control. The helper stores the liquid
material beside the liquid shader. The scene stays open for review. Place
the clear vessel under **Moving Display** and use the same centered
dimensions as the liquid proxy.

The pickup root pose uses VRC Object Sync. The brief desktop Use shake moves
the visual child from a shared start time and sends its result through the
same pose filter used in VR. The holder is the only motion source. On
release or owner loss the new pose settles to the dock while acceleration and
angular terms are zero. Input older than 600 ms is discarded locally.
The owner keeps the measured mix and reset generation in manual sync so a
late joiner can reconstruct an approximate state. Reset requests can be sent
by any visitor while the container is docked.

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

With the analytic two-second motion trace on Windows Clang, the
unlike-neighbor fraction rose from 7.90% to a 14.51% peak. It was 10.37% at
docking and 10.86% at the first check three seconds after docking. At that
check, the 25th-percentile oil particle was 1.57 diameters above the
75th-percentile water particle.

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

Run the full GLES trace with:

```sh
LIBGL_ALWAYS_SOFTWARE=1 MESA_GLES_VERSION_OVERRIDE=3.1 python3 \
  examples/water-oil-md/tests/gles_liquid.py \
  build/water-oil-md-model/udoncl/water-oil-md-unity-library/artifact \
  build/water-oil-md-model/gles-liquid
```

It advances the generated dynamics, compares all density samples and the
mixing reduction to independent references, then saves `rest-left.png`,
`rest-right.png`, `disturbed-left.png` and `disturbed-right.png` to the
selected output directory. The test requires visible blue water, amber oil,
transparent headspace and distinct left and right perspectives. The measured
field overlap increased from 0.0928 at rest to 0.1330 during disturbance.
The fixture uses the kernels' logical draw widths. The Unity importer pads
the fragment buffers to a shared physical width, which the Quest timing
measurement needs to include.

Run [`tests/compile_driver.ps1`](tests/compile_driver.ps1) with the Editor
installation, a prepared SDK project's assembly directory via
`-SdkProjectDirectory`, the artifact and a dedicated output directory.
This compiles the C# driver, generated binding and Editor assembly helper
against the installed SDK.
Unity's UdonSharp import and ClientSim behavior are separate checks.

For the provisional PC review, confirm that UdonSharp imports both behaviors
and that the rendered liquid appears in ClientSim. Pick up the container,
use it once, release it and watch the dock return while the liquid continues
moving. Reset twice after docking and compare starting layers. Check that a
reset sent while another client holds the container leaves its generation
unchanged. In a two-client review, transfer ownership and disconnect the
holder during a shake. The new owner should stop the shake and return to the
dock. A late joiner should see the latest broad mixing stage and the current
reset generation.

## Quest acceptance

Use the [isolated probe scene](prototype/README.md#wire-an-isolated-unity-scene)
first, with Unity 2022.3.22f1, the matching Worlds SDK and the Android target
set to OpenGLES3. Use **Compile and show code** in the Shader Inspector to
force OpenGL ES compilation of the generated target 5.0 kernel and transfer
passes and the liquid display variants. Save the generated code and compile
logs. [Unity Shader Inspector](https://docs.unity3d.com/2022.3/Documentation/Manual/class-Shader.html)

Run the SDK's Android Build & Test procedure locally and capture the probe's
upload, dispatch and readback log plus the liquid view from each eye.
[VRChat Android Build & Test](https://creators.vrchat.com/platforms/android/build-test-mobile/)

After the full model and renderer are available in an isolated candidate,
compare exhibit-off and exhibit-on captures on the same Quest device. Hold
scene, view path, refresh rate and render scale fixed. Compare resting and
shaken periods. Report sample counts and the 95th-percentile additional
GPU frame time.
Record the pickup/return in desktop ClientSim and use the clients to test reset,
late joining and ownership handoff. Software GLES timings are host diagnostics.
