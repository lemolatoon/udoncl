# CartPole ONNX exhibit

The policy takes a float32 row `observation[1,4]` in the order cart position,
cart velocity, pole angle, and pole angular velocity (meters, meters/second,
radians, radians/second). It emits `logits[1,2]` for negative and positive cart
force. An equal pair chooses the negative action.

The controller uses the classic CartPole dynamics with explicit Euler steps of
0.02 seconds, cart mass 1 kg, pole mass 0.1 kg, and pole half-length 0.5 m. The
actions apply −10 N and +10 N. Before the first result, the applied force is zero.
Once inference is in flight, physics keeps using the last completed action.
The observation fed into the model is predicted two steps ahead using that
same force. The prediction never updates the actual simulation state.
An avatar push is a horizontal perturbation at the pole, approximated by a
bounded change in pole angular velocity. The same disturbance representation
and predicted observation are used for training and evaluation.

## Artifact

From the UdonCL repository root with the compiler SDK built and the Python
packages of `scripts/requirements-onnx.txt` installed, train, configure, and
build:

```powershell
python examples/cartpole/train_policy.py
cmake -S examples/cartpole -B build/cartpole -G Ninja `
  "-DCMAKE_PREFIX_PATH=$PWD" `
  "-DUDONCL_CARTPOLE_ONNX_MODEL=$PWD/build/cartpole-policy/cartpole.onnx"
cmake --build build/cartpole --target cartpole
```

Choose **Tools → udoncl → Import Artifacts...** and select
`build/cartpole/udoncl/cartpole/artifact`. The program is named `cartpole`.
The generated UdonSharp binding exposes initialization, an observation write,
an asynchronous model run and logits read, and disposal.

The training command writes `build/cartpole-policy/report.json` with the model
hash, evaluation seeds, survival totals, and reference observations, logits,
and actions. The held-out weak push is ±0.55 rad/s after one second of warm-up.
The controller must survive another five seconds in at least 80% of those
trials with the simulated action delay.

Configure the repository build with `UDONCL_ENABLE_NATIVE_ONNX_TESTS=ON` and
build `native-onnx-test`. From the repository root, run
`python examples/cartpole/check_native.py` with that build's path in
`--build-dir` if it differs from `build/udoncl`. The test compiles the
original `host.c` for synchronous and asynchronous Native execution, then
checks the renderer's logits and actions against the ONNX Runtime reference
in the training report, including the equal-logit tie break.
`ctest --test-dir build/udoncl -R CartPoleTest.MatchesTrainedPolicy` also runs
policy training through its CTest fixture.

## Unity setup

1. Import the artifact into the Unity project and choose **Add after
   Compile** to place the `UdonclCartpoleBinding` prefab in the scene. Copy
   the files from this example's `unity` directory into `Assets`, preserving
   their `.meta` files. UdonSharp adds a behaviour only through the program
   asset of its script, so keep `CartPoleExhibit.asset` next to
   `CartPoleExhibit.cs`.
2. Create `CartPoleRig` and attach `CartPoleExhibit`. Assign the
   `UdonclCartpoleBinding` scene instance to **Binding** and the rig's
   Transform to **Rail Origin**. **Status Label** optionally takes a
   TextMeshPro text that shows the exhibit's phase.
3. Add `CartRoot` at local position `(0, 0.75, 0)` and put `PolePivot` under it at
   local position `(0, 0.08, 0)`. Assign them to their respective controller
   fields. Keep both Transform scales at 1. Add a cart mesh under `CartRoot`
   and a pole mesh under `PolePivot`. For a 0.70 m pole built from a cube,
   use local position `(0, 0.35, 0)` and scale `(0.045, 0.70, 0.045)`.
4. Wire the Start, Stop, Left, and Right UI buttons using each Button's
   `On Click ()` event. Target the backing UdonBehaviour for `CartPoleExhibit`,
   select `UdonBehaviour.SendCustomEvent`, and enter `StartExhibit`,
   `StopExhibit`, `PushLeft`, or `PushRight` respectively. The rig begins stopped.

## Network authority

A single world object owns the simulation and policy inference. Player pushes
are applied on that owner. Other clients render interpolated snapshots of the
cart position, pole angle, and trial state. The owner bounds and combines the
pushes received before each physics step. Any nearby player can start or push
the exhibit, and its owner can stop it. A failed trial restarts after a short
pause. When ownership changes, the new owner starts a fresh trial. Players
who join an active exhibit receive the current synchronized snapshot.

Unity inference latency must be measured in the actual PC client. The native
policy evaluation and Unity import check cover separate parts of the pipeline.
Enable `Log Policy Diagnostics` in the controller to report the age of completed
inferences in 20 ms physics ticks.
