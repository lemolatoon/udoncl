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

After building the repository's `onnx-host-trace` target, run
`python examples/cartpole/check_native.py` from the repository root. It
compiles the trained policy as an ONNX Host library, runs it natively, and
compares its logits and actions with the ONNX Runtime reference cases of the
report, including an equal-logit input that exercises the action tie break.
The `cartpole-policy` and `cartpole-native` CTests run both steps.
