# Water MD

`WaterMd` melts an ice block of 4096 water molecules with the players' hands.
It drives `UdonclWaterMdBinding`, the generated U# binding of the water MD
example
([`examples/water-md`](https://github.com/lemolatoon/udoncl/tree/master/examples/water-md)):
the mW model of Molinero and Moore, simulated on the GPU in a closed
56 × 112 × 56 Å box. A Langevin bath pulls every molecule toward the target
temperature of its cell of an 8 × 8 × 8 grid. Cells near a hand get a hot
target and melt; the rest stay at 200 K, which holds the ice. The sample
leaves gravity and friction at the Host's defaults, under which the melted
water slumps and spreads over the floor.

| File | Contents |
| --- | --- |
| `WaterMd.cs` | The U# behaviour: the dynamics, the heating, the sync and the display setup |
| `WaterMd.asset` | The UdonSharp program asset of `WaterMd.cs`; UdonSharp compiles it after the import |
| `WaterMdParticles.shader` | `UdonCL/Samples/Water MD Particles`: draws every molecule from the binding's Device buffers |
| `WaterMdParticles.mat` | A material with that shader |

## What it does

- **Start.** `OnEnable` starts `Initialize` one frame later. Initialize builds
  the ice block at rest on the floor of the box.
- **Every frame.** `StartStep(stepsPerFrame)` advances the dynamics by
  `stepsPerFrame` steps of 10 fs. The binding runs one command at a time, so
  while a command is in flight the next call returns `StatusBusy` and the
  sample retries on the next frame. A `Start*` call can complete the export
  and send its completion event before it returns, so the sample marks a
  command in flight before each call and clears the mark again only when the
  call fails.
- **Display.** The behaviour builds a mesh of 4096 quads whose vertex
  positions are ignored. The shader reads molecule `v / 4` of vertex `v`
  from `GetParticlesTexture()` (texel `2 i` holds x, y, z) and draws a disc
  there. It colours the disc by the molecule's tetrahedral order `q` from
  `GetOrderTexture()` (texel `i`): white from `q` = 0.85, blue up to 0.7,
  around the 0.8 that counts as liquid. U# reads no positions. Even intact
  ice shows some blue discs: surface molecules have fewer than four
  tetrahedral neighbors, and a free block of this size has a premelted
  surface film; in a long native run 6 to 8 % of a resting block's
  molecules count as liquid at 200 K.
- **Heating.** The owner of the behaviour maps the hands of every player
  (`GetBonePosition` of both hands) and every **Heater** transform into the
  grid. Every cell within **Heat Radius** of one gets **Heat Temperature**
  (450 K by default); the others get **Base Temperature** (200 K). The grid
  is in 0.1 K units, the unit of `set_temperature_grid`. When the grid
  changes, the owner syncs it, and every player uploads it with
  `StartSetTemperatureGrid`, only on a change, and retries while the binding
  is busy.
- **Measuring.** Every **Measure Interval** seconds each player runs
  `StartMeasureLiquidFraction`. It computes the order the display colours by.
  The owner then reads the liquid fraction of every cell with
  `TryReadLiquidFraction` and syncs it.
- **Late joiners.** A player who joins after cells melted runs `Initialize`,
  then `StartSetTemperatureGrid` with the synced grid, then
  `StartInitializeFromLiquidFraction` with the synced fraction. That restarts
  from the ice block and pre-melts every cell above 500 per mille for 5 ps.
  The melted cells come back liquid, but the shape the water flowed into
  does not.
- **End.** `OnDisable` calls `TryDispose`, once no command is in flight.

The behaviour uses `BehaviourSyncMode.Manual` and syncs the grid
(`syncedGrid`, 512 ints), the last measured fraction (`syncedFraction`, 512
ints) and whether one was measured. Each player runs their own dynamics;
the 4096 molecules are never synced, so the molecules of two players differ
while the melted cells agree.

## Setup

1. Choose **Tools → udoncl → Examples → Import Water MD**. To build the
   artifact yourself instead, build `examples/water-md` as its README
   describes and import its `artifact` directory with **Tools → udoncl →
   Import Artifacts...**. Choose **Add after Compile** to place the
   `UdonclWaterMdBinding` prefab in the scene.
2. Create an empty GameObject where the box should start; the box spans
   1.12 × 2.24 × 1.12 m along its +x, +y and +z axes with the default
   **Metres Per Angstrom** of 0.02. Add a `MeshFilter`, a `MeshRenderer` with
   the `WaterMdParticles` material, and `WaterMd`. UdonSharp adds a behaviour
   only through the program asset of its script: keep `WaterMd.asset` next to
   `WaterMd.cs`. If you copy the script elsewhere, create an UdonSharp
   program asset whose **Source Script** is the copy.
3. Assign the `UdonclWaterMdBinding` scene instance to the **Binding** field
   of `WaterMd`. Optionally add a child transform to **Heaters** to heat the
   block without hands, for example in the Editor.
4. Enter Play Mode. The ice block appears at the bottom of the box. Move a
   hand (or a heater) into the block: within a few seconds the cells around
   it melt and their molecules turn blue after the next measurement.

Real multi-player sync is checked by hand only: build and test the world
with two clients (**Build & Test** with a client count of 2), melt part of
the block in one, then join with another client.
