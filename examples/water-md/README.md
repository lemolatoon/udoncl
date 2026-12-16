# Water MD: melting an ice block with mW water

This example simulates 4096 water molecules on the GPU in a closed box and
lets U# heat parts of it. An ice Ih block rests on the floor of a
108 × 112 × 72 Å box. A Langevin bath pulls every molecule toward the target
temperature of its grid cell, and U# sets those targets. U# can read back the
liquid fraction of every cell, and a player who joins late can rebuild an
approximation of the current state from it.

The model is the coarse-grained mW water of V. Molinero and E. B. Moore,
"Water Modeled As an Intermediate Element between Carbon and Silicon",
*J. Phys. Chem. B* **113**, 4008 (2009). Each molecule is one particle, and
the particles interact through a Stillinger–Weber potential with a two-body
term and a three-body term.

| File | Contents |
| --- | --- |
| [`host.c`](host.c) | The Host C: it owns every Device buffer, the dispatch sequence, and the U# exports |
| [`device.cl`](device.cl) | The eight OpenCL C kernels: the neighbor list, the forces, the integrator, the order parameter, and the liquid fraction |
| [`water_md.h`](water_md.h) | The constants the Host and the Device share |
| [`CMakeLists.txt`](CMakeLists.txt) | The Unity library build through `find_package(UdonCL)` |

## Build

From the repository root, after building the compiler:

```powershell
cmake -S examples/water-md -B build/water-md-cmake -G Ninja `
  -DUdonCL_DIR="$PWD/cmake"
cmake --build build/water-md-cmake --target water-md-unity-library
```

To import the library, use **Tools → udoncl → Import Artifacts...** and pick
`build/water-md-cmake/udoncl/water-md-unity-library/artifact`. The program is
named `water_md`, and its U# binding is `UdonclWaterMdBinding`. Every Device
buffer is an RGBA32 float texture (`DEVICE_TEXEL_FORMAT rgba32_float`). The
`WATER_MD_TEXEL_FORMAT` cache variable overrides the texel format; only the
native tests on Linux need that.

## Model and units

The units are Å, fs, g/mol, kcal/mol and K.

| Quantity | Value |
| --- | --- |
| Molecules | 4096 mW particles, mass 18.015 g/mol |
| Box | [0, 108] × [0, 112] × [0, 72] Å, reflecting walls, y is vertical |
| Initial state | An ice Ih block of 11 × 7 orthorhombic cells at 0.98 g/cm³, centred in x and z, 1 Å above the floor, at rest (about 48 Å high) |
| Time step | 10 fs, velocity Verlet |
| Neighbor list | 16 entries per molecule within 5.0 Å (nearer bands first), mutual entries only, rebuilt every 10 steps by an all-pairs gather |
| Bath | Langevin toward the target of the molecule's cell, with friction γ: v ← c v + √((1 − c²) k T / m) ξ, c = e^(−γ dt), ξ from a PCG hash of the step, the seed and the molecule |
| Grid | 8 × 8 × 8 cells of 13.5 × 14 × 9 Å, cell index ix + 8 iy + 64 iz |
| Floor | Effective wetting within 8 Å of the floor, with a 4 kcal/mol well at targets of 300 K or above |
| Liquid | A molecule whose tetrahedral order q (four nearest neighbors within 3.2 Å) is below 0.8 |

The model starts the block at rest instead of drawing Maxwell–Boltzmann
velocities. The bath heats the block to its targets within about 2 ps (200
steps at the default friction). Starting at rest needs no random state on the
Host, and it is the same start that a late join pre-melts from.

### Parameters

| Parameter | Default | Set by |
| --- | --- | --- |
| Target temperature of every cell | 200 K (2000 in 0.1 K units) | `set_temperature_grid` |
| Gravity toward −y | 1e-6 Å/fs² (about 4600 bar at the floor of the block) | `set_parameters` |
| Friction γ | 0.003 /fs | `set_parameters` |
| Bath seed | the argument of `initialize` | `initialize` |
| Steps per call | the argument of `step` | `step` |

mW ice Ih melts at about 274.6 K in bulk. The block is about 5 nm across,
and a third of its molecules are surface molecules, so its surface premelts
and it melts lower; the default gravity presses on it and lowers its melting
point further. At 200 K it stays ice: in the native long run
(`LongWaterMdTest.IceHoldsAndOnlyTheHeatedCornerMelts`) the liquid share of a resting block goes from 0.06 to
0.08 in 150 ps, mostly surface molecules whose order is below 0.8. At 230 K
the share reaches 0.11 to 0.16 in 150 ps. At 450 K a cell melts to a liquid
fraction of about 650 per mille within 5 ps; with a 2 × 2 × 2-cell corner at
450 K, the corner melts to about 0.6 and cells with at least two intervening
cold columns stay at about 0.10 for 150 ps at 200 K.

The exhibit approximates a wettable tray with an additional downward force
near the reflecting floor. Its strength is zero at bath targets up to 250 K,
then ramps linearly to full strength at 300 K. For a fixed target, the
force comes from a quadratic well that vanishes 8 Å above the floor. This
effective surface interaction encourages a warm melt to spread and leaves
the cold ice under the original gravity and mW forces. The integrator
applies it in both half kicks, using the bath target of the molecule's
current cell.

In `LongWaterMdTest.LiquidSpreadsAndSlumpsOnTheFloor`, the whole block melts for 5 ps at 450 K, then
flows for 20 ps at 300 K. The condensed layer within 5 Å of the floor covers
about 2,688 Å² as ice, 4,000 Å² at 10 ps and 5,376 Å² at 25 ps. Its
floor-level X/Z widths grow from 46 × 51 Å to 71 × 69 Å, and the mean height
drops from about 22.5 Å after the heat pulse to 16.4 Å. Friction of
0.001 /fs or less can let the liquid outrun the neighbor list, which then
misses close pairs.

## Exports

Every export returns an OpenCL status:

| Status | Meaning |
| --- | --- |
| `CL_SUCCESS` (0) | The export succeeded. |
| `CL_INVALID_VALUE` (−30) | An argument was invalid. The export changed nothing. |
| `CL_INVALID_OPERATION` (−59) | The export was called before `initialize`, after `dispose`, or as a second `initialize`. |
| Another code | The first OpenCL error. |

The binding runs an export that launches Device work asynchronously, as a
`Start*` method with a completion event. While any export or public-buffer
readback is pending, every other method of the binding returns `StatusBusy`
(−2) before it reaches the Host. U# then retries on a later frame.

| C export | U# method | Behaviour |
| --- | --- | --- |
| `int initialize(int seed)` | `StartInitialize(int seed, receiver, event)` | Creates the Device objects and builds the ice block at rest. Builds its neighbor list and computes its forces. Sets the grid to 200 K and gravity and friction to their defaults. |
| `int step(int steps)` | `StartStep(int steps, receiver, event)` | Advances `steps` steps of 10 fs (0 does nothing, a negative count is `CL_INVALID_VALUE`). Every step ends in `particles`. |
| `int set_temperature_grid(udon_int32_array_t grid)` | `StartSetTemperatureGrid(int[] grid, receiver, event)` | Sets the 512 targets (0.1 K units, each in [0, 10000]) and uploads the whole grid. A wrong length or value is `CL_INVALID_VALUE`. |
| `int set_parameters(float gravity, float friction)` | `TrySetParameters(float gravity, float friction, out int result)` | Sets gravity and friction for the next steps. Both must be finite, and the friction must not be negative. |
| `int measure_liquid_fraction(void)` | `StartMeasureLiquidFraction(receiver, event)` | Builds a neighbor list of `particles` of its own, runs the order and fraction kernels, and reads the fraction back, which takes at least one frame. The steps keep their list, so a measurement does not change the dynamics. |
| `int read_liquid_fraction(udon_int32_array_t fraction)` | `TryReadLiquidFraction(int[] fraction, out int result)` | Copies the last measurement: 512 ints, the liquid molecules per thousand in each cell (0 for an empty cell). Returns `CL_INVALID_OPERATION` before a measurement since the last (re)start, and `CL_INVALID_VALUE` for a length other than 512. |
| `int initialize_from_liquid_fraction(udon_int32_array_t fraction)` | `StartInitializeFromLiquidFraction(int[] fraction, receiver, event)` | For a late joiner: rebuilds the ice block at rest, then pre-melts it. See [Late joiners](#late-joiners). The values are the 512 per-mille values `ReadLiquidFraction` returns, each in [0, 1000]. |
| `int dispose(void)` | `TryDispose(out int result)` | Releases everything. `initialize` may run again. |

A `Start*` method can send its completion event before it returns, when the
export finishes within the frame's budget; a `step` usually does. Mark a
command in flight before the call, not after it (see the package README).
A `Start*` method reports two statuses. Its completion event reads the
binding status with `Get<Export>Status()` and the Host's OpenCL status with
`TryGet<Export>Result(out int)`.

## Display buffer

The public buffer `particles` (`UDONCL_PUBLIC(float)`, `CL_MEM_READ_WRITE`)
is state A, and every export that advances the dynamics ends in it. It holds
8 float words per molecule:

```text
word 8 i + 0..7:  x, y, z, 0, vx, vy, vz, 0      (Å, Å/fs)
```

It is a 2048 × 4 RGBA32 float texture with four words per texel. Molecule
`i` is texel `2 i` (x, y, z, 0) and texel `2 i + 1` (vx, vy, vz, 0), and
texel `t` lies at (`t % 2048`, `t / 2048`). A display shader reads the
RenderTexture directly, so U# reads no positions.

The binding returns that RenderTexture from `GetParticlesTexture()`, with
the constants `ParticlesElementCount` (32768), `ParticlesTextureWidth` (2048)
and `ParticlesTextureHeight` (4). Call `EnsureDeviceBuffersCreated()` (every
`Start*` method also does) before you read it, and assign it to the display
material once: it is a RenderTexture asset of the imported library, the same
for the life of the binding. Its texels are word-packed, not an image: with
`rgba32_float` the r, g, b and a of a texel are four consecutive float words.
A shader that draws while a step is in flight sees the state of some step;
the binding makes no stronger promise (see the accessor's documentation in
`binding.cs`).

A second public buffer, `order` (`UDONCL_PUBLIC(float)`), holds the
tetrahedral order of every molecule at the last `measure_liquid_fraction`: 4
float words per molecule, `q, n, 0, 0`, where `n` is the number of order
neighbors. Molecule `i` is texel `i` of `GetOrderTexture()` (a 2048-wide
RGBA32 float texture; see `OrderTextureWidth` and `OrderTextureHeight`), so a
display can colour each molecule by `q` (below 0.8 counts as liquid). Before
the first measurement since `initialize` the texture holds no orders.

The binding also offers `TryWriteParticles(float[])` and
`StartReadParticles(float[], receiver, event)`, for a full copy of 32768
words. The protocol does not use them. A write replaces state A, but the
forces and the neighbor list of the old state remain until the next rebuild.

## How U# drives it

1. **Start.** In `OnEnable`, one frame later, call `StartInitialize(seed)`.
   In its completion event, check `GetInitializeStatus()` and
   `TryGetInitializeResult`.
2. **Every frame.** Call `StartStep(stepsPerFrame)`. Each step is three
   dispatches, plus three more every 10 steps for the neighbor list. If the
   previous step has not completed, the call returns `StatusBusy`; skip that
   frame.
3. **Heating.** When the heated cells change, build the 512-int grid and call
   `StartSetTemperatureGrid`. Retry on `StatusBusy`. Upload the grid only on a
   change, because a U# array costs about 2 to 4 µs per element to upload.
4. **Sync.** The owner periodically calls `StartMeasureLiquidFraction`. In its
   completion event, it calls `TryReadLiquidFraction(int[512])` and publishes
   the array, together with the grid, through synced variables. Each client
   runs its own dynamics; the particle state is not synced.
5. **Late join.** A late joiner runs `StartInitialize`, then
   `StartSetTemperatureGrid` with the synced grid, then
   `StartInitializeFromLiquidFraction` with the synced fraction. After that it
   steps as above.
6. **End.** In `OnDisable`, call `TryDispose`.

### Late joiners

`initialize_from_liquid_fraction` restarts from the ice block at rest. It
then runs a 500-step (5 ps) pre-melt phase: every cell whose fraction exceeds
500 per mille has a target of 450 K, and every other cell keeps the target of
the grid U# set last. After the phase, it uploads that grid again. In the
native test, cells marked liquid reach about 650 per mille (the plateau of a
melted cell under this order criterion), and the cells one cell away from
them stay below 100. This is an approximation: the melted cells end up
liquid, but the shape the water flowed into on the other Host is not
reproduced. Like `initialize`, the phase starts the step count at 0.

## Dispatch budget

The Host binds fixed buffers at every dispatch site and loops over steps
instead of unrolling them. The state ping-pongs between `particles` (A) and a
private state B. Each step runs drift A → B, the forces of B, and kick B → A;
the forces of A after a kick are those of B. A (re)start computes the forces
of A itself. A measurement builds a neighbor list of its own, so it leaves
the list of the steps alone. Every static buffer combination of a kernel is
one dispatch site with one Udon heap material slot. The force kernel has two
(state A and state B), the mutual-list kernel has two (the list of the steps
and that of a measurement), and every other kernel has one, which makes 10 of
the 512 slots for the whole program:

| Work | Dispatches |
| --- | --- |
| A step | 3 (drift, forces, kick) |
| A neighbor-list build (every 10 steps, and the list of a measurement) | 3 (count, build, mutual) |
| `initialize` | 4 (a rebuild and the forces) |
| `measure_liquid_fraction` | 5 (its own list, order, fraction) and one readback |
| `initialize_from_liquid_fraction` | 1651 (4 + 500 steps with 49 rebuilds) |

The Host uploads the state once per (re)start. It uploads the grid only from
`set_temperature_grid` and around a pre-melt phase. It reads the 2048
fraction words back only in a measurement.

## Tests

Run the native renderer tests with `-DVRC_ENABLE_NATIVE_FRAGMENT_TESTS=ON`.

- `WaterDeviceTest` reads back all eight Device kernels from the shipped
  Water MD artifact against the independent C++ reference. These cases
  check dense neighbor overflow, mutual lists, forces and energy, wall
  reflections, the seeded thermostat, local order and liquid fractions.
  The longer cases also check energy convergence, staged cooling, and
  melting in a heated region. Run them with
  `ctest --preset udoncl -R '^WaterDeviceTest[.]'`.
- `water-md-example-unity-library`
  ([`build_water_md_package.py`](../../tests/infrastructure/build_water_md_package.py))
  builds this example through the package to Udon Assembly. It checks
  `ready_for_unity`, the exports, the public buffer, the binding methods, and
  the material budget.
- `WaterMdTest` compiles the same Host C and Device sources to Native AOT
  and compares sync and async readbacks bit for bit. The cases check the
  lattice within 2e-5 Å, initial forces against the independent reference,
  the simulation lifecycle, the grid and parameter status codes, the
  measured liquid fraction, and the restored grid after pre-melting half
  the cells. Run them with `ctest --preset udoncl -R '^WaterMdTest[.]'`.
- `LongWaterMdTest.IceHoldsAndOnlyTheHeatedCornerMelts` runs the Host for
  two 150 ps runs at the defaults: a resting block at 200 K, whose
  liquid share must stay below 0.10 without growing, and a block with a
  2 × 2 × 2-cell corner at 450 K, whose corner must melt (above 0.45) while
  cells past two intervening cold columns along x or z stay below 0.12 at
  every measurement.
- `LongWaterMdTest.LiquidSpreadsAndSlumpsOnTheFloor`
  pre-melts the whole block for 500 steps at 450 K and runs 2000 steps at
  300 K with the default gravity and friction. From the pre-melted state the
  top of the liquid (98th percentile of the height) must drop at least
  5.5 Å and its mean height at least 5 Å. The condensed floor layer must
  reach 175% of the ice block's footprint and grow at least 10 Å along
  each floor axis. The bath must hold 300 ± 15 K and fewer than 20 molecules
  may evaporate.

To run both long simulations, set `UDONCL_RUN_WATER_MD_LONG=1` in the shell
that runs `ctest --preset udoncl -R '^LongWaterMdTest[.]'`.

## Unity Package Sample

The **Water MD** Package Sample of the UdonCL package
([`Samples~/Water MD`](../../unity/Packages/com.lemolatoon.udoncl/Samples~/Water%20MD))
follows the protocol above. It heats the cells near the players' hands, draws
the molecules from `GetParticlesTexture()` coloured by `GetOrderTexture()`,
and syncs the grid and the measured fraction. The package bundles this
example's artifact, which **Tools → udoncl → Examples → Import Water MD**
imports. The `water-md-sample` CTest checks the sample against the binding
generated by the compiler. To generate a local Unity package with the
importable examples, follow the [package staging steps](../../docs/vpm-release.md#validate-locally).
