"""Train and verify a disturbed CartPole controller, then export static ONNX."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


TICK_SECONDS = 0.02
GRAVITY = 9.8
CART_MASS = 1.0
POLE_MASS = 0.1
POLE_HALF_LENGTH = 0.5
ACTION_FORCE = 10.0
POSITION_LIMIT = 2.4
ANGLE_LIMIT = np.deg2rad(12.0)
WEAK_KICK = 0.55
STRONG_KICK = 3.5
HIDDEN = 8
PARAMETERS = 4 * HIDDEN + HIDDEN + 2 * HIDDEN + 2
EVALUATION_EPISODES = 64
WARMUP_TICKS = 50
RECOVERY_TICKS = 250


@dataclass(frozen=True)
class Trials:
    initial: np.ndarray
    kicks: np.ndarray
    delays: np.ndarray


def make_trials(
    rng: np.random.Generator, episodes: int, ticks: int, max_delay: int
) -> Trials:
    initial = rng.uniform(-0.05, 0.05, (episodes, 4))
    kicks = np.zeros((ticks, episodes))
    delays = rng.integers(1, max_delay + 1, size=(ticks, episodes))
    return Trials(initial, kicks, delays)


def weights(parameters: np.ndarray) -> tuple[np.ndarray, ...]:
    parameters = parameters.astype(np.float32)
    size = parameters.shape[0]
    first = parameters[:, : 4 * HIDDEN].reshape(size, 4, HIDDEN)
    offset = 4 * HIDDEN
    first_bias = parameters[:, offset : offset + HIDDEN]
    offset += HIDDEN
    second = parameters[:, offset : offset + 2 * HIDDEN].reshape(size, HIDDEN, 2)
    second_bias = parameters[:, offset + 2 * HIDDEN :]
    return first, first_bias, second, second_bias


def logits(state: np.ndarray, policy: tuple[np.ndarray, ...]) -> np.ndarray:
    first, first_bias, second, second_bias = policy
    hidden = np.maximum(state.astype(np.float32) @ first + first_bias[:, None, :], 0)
    return hidden @ second + second_bias[:, None, :]


def integrate(state: np.ndarray, force: np.ndarray) -> np.ndarray:
    x, speed, angle, angular_speed = (state[..., index] for index in range(4))
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)
    total_mass = CART_MASS + POLE_MASS
    pole_mass_length = POLE_MASS * POLE_HALF_LENGTH
    momentum = (force + pole_mass_length * angular_speed**2 * sin_angle) / total_mass
    angular_acceleration = (GRAVITY * sin_angle - cos_angle * momentum) / (
        POLE_HALF_LENGTH * (4.0 / 3.0 - POLE_MASS * cos_angle**2 / total_mass)
    )
    acceleration = (
        momentum - pole_mass_length * angular_acceleration * cos_angle / total_mass
    )
    return np.stack(
        (
            x + TICK_SECONDS * speed,
            speed + TICK_SECONDS * acceleration,
            angle + TICK_SECONDS * angular_speed,
            angular_speed + TICK_SECONDS * angular_acceleration,
        ),
        axis=-1,
    )


def run_trials(
    parameters: np.ndarray, trials: Trials, prediction_ticks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed physics, one inference in flight, and a held action between results."""
    policy = weights(parameters)
    count, episodes = len(parameters), len(trials.initial)
    state = np.broadcast_to(trials.initial, (count, episodes, 4)).copy()
    alive = np.ones((count, episodes), dtype=bool)
    survived = np.zeros((count, episodes), dtype=np.int32)
    fitness = np.zeros((count, episodes))
    force = np.zeros((count, episodes))
    pending_force = np.zeros((count, episodes))
    due = np.zeros(episodes, dtype=np.int32)

    for tick, kick in enumerate(trials.kicks):
        state[..., 3] += np.where(alive, kick, 0)
        available = due == tick
        if available.any():
            force[:, available] = pending_force[:, available]
            observation = state[:, available, :]
            # Estimate the state at action application using the currently held force.
            for _ in range(prediction_ticks):
                observation = integrate(observation, force[:, available])
            scores = logits(observation, policy)
            # Lowest index wins a tie, like the U# controller.
            action = scores[..., 1] > scores[..., 0]
            pending_force[:, available] = np.where(action, ACTION_FORCE, -ACTION_FORCE)
            due[available] = tick + trials.delays[tick, available]

        next_state = integrate(state, force)
        # Survival is the reward; a small dense bonus prefers remaining centered and upright.
        deviation = np.abs(next_state[..., 0]) / POSITION_LIMIT + (
            np.abs(next_state[..., 2]) / ANGLE_LIMIT
        )
        fitness += alive * (1.0 + 0.05 * np.maximum(0.0, 1.0 - deviation / 2.0))
        still_balanced = (np.abs(next_state[..., 0]) <= POSITION_LIMIT) & (
            np.abs(next_state[..., 2]) <= ANGLE_LIMIT
        )
        alive &= still_balanced
        survived += alive
        state = np.where(alive[..., None], next_state, state)

    return fitness, survived


def feedback_parameters(log_gains: np.ndarray) -> np.ndarray:
    """Encode signed linear feedback in a fixed ONNX-friendly ReLU layer."""
    first = np.concatenate((np.eye(4), -np.eye(4)), axis=1)
    parameters = np.zeros((len(log_gains), PARAMETERS))
    parameters[:, : 4 * HIDDEN] = first.reshape(-1)
    gain = np.exp(log_gains)
    second = parameters[:, 5 * HIDDEN : 7 * HIDDEN].reshape(len(log_gains), HIDDEN, 2)
    second[:, :4, 0] = -gain
    second[:, :4, 1] = gain
    second[:, 4:, 0] = gain
    second[:, 4:, 1] = -gain
    return parameters


def train(
    rng: np.random.Generator,
    epochs: int,
    population: int,
    max_delay: int,
    prediction_ticks: int,
) -> np.ndarray:
    """Learn feedback gains by cross-entropy policy search on episode rewards."""
    # Broad search in positive feedback gains, with angular observations initially
    # weighted more than cart motion since they govern the fast unstable mode.
    mean = np.log([0.12, 0.4, 4.0, 1.0])
    std = np.array([1.2, 1.1, 1.3, 0.7])
    champion = mean.copy()
    selected = champion.copy()
    selection = make_trials(rng, 72, 300, max_delay)
    selection.kicks[WARMUP_TICKS, 24:48:2] = WEAK_KICK
    selection.kicks[WARMUP_TICKS, 25:48:2] = -WEAK_KICK
    selection.kicks[WARMUP_TICKS, 48::2] = 0.7
    selection.kicks[WARMUP_TICKS, 49::2] = -0.7
    selection_score = (-1, -1.0)
    elite_count = max(8, population // 10)
    for epoch in range(epochs):
        trials = make_trials(rng, 20, 360, max_delay)
        for episode in range(len(trials.initial)):
            before, after = rng.integers([45, 170], [100, 250])
            trials.kicks[before, episode] = rng.uniform(-0.8, 0.8)
            trials.kicks[after, episode] = rng.uniform(-0.8, 0.8)
        candidates = rng.normal(mean, std, (population, 4))
        candidates[0] = champion
        candidates[1] = mean
        rewards, survived = run_trials(
            feedback_parameters(candidates), trials, prediction_ticks
        )
        score = rewards.mean(axis=1) + 0.25 * rewards.min(axis=1)
        ranked = np.argsort(-score, kind="stable")
        champion = candidates[ranked[0]].copy()
        elite = candidates[ranked[:elite_count]]
        mean = 0.3 * mean + 0.7 * elite.mean(axis=0)
        std = np.maximum(0.08, 0.25 * std + 0.75 * elite.std(axis=0))
        scores, results = run_trials(
            feedback_parameters(candidates[ranked[:elite_count]]), selection, prediction_ticks
        )
        totals = np.count_nonzero(results == len(selection.kicks), axis=1)
        for index, score in enumerate(scores.mean(axis=1)):
            key = (int(totals[index]), float(score))
            if key > selection_score:
                selection_score = key
                selected = candidates[ranked[index]].copy()
        survived_all = np.count_nonzero(survived[ranked[0]] == len(trials.kicks))
        print(
            f"epoch={epoch + 1} training_survival={survived_all}/{len(trials.initial)}",
            flush=True,
        )
    return feedback_parameters(selected[None, :])[0]


def export_policy(parameters: np.ndarray) -> onnx.ModelProto:
    tensors = [array[0] for array in weights(parameters[None, :])]
    names = ["input_weights", "input_bias", "output_weights", "output_bias"]
    graph = helper.make_graph(
        [
            helper.make_node("Gemm", ["observation", *names[:2]], ["hidden"]),
            helper.make_node("Relu", ["hidden"], ["features"]),
            helper.make_node("Gemm", ["features", *names[2:]], ["logits"]),
        ],
        "cartpole_policy",
        [helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])],
        [
            numpy_helper.from_array(array, name)
            for array, name in zip(tensors, names, strict=True)
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="udoncl.cartpole",
        opset_imports=[helper.make_opsetid("", 13)],
        ir_version=8,
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def verify_logits(parameters: np.ndarray, model_bytes: bytes) -> tuple[float, list[dict]]:
    rng = np.random.default_rng(97131)
    samples = rng.uniform([-2.4, -2, -0.21, -2], [2.4, 2, 0.21, 2], (128, 4))
    fixed = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 0, WEAK_KICK],
            [0, 0, 0, -WEAK_KICK],
            [0, 0.1, 0.12, 0.6],
            [0, -0.1, -0.12, -0.6],
        ]
    )
    inputs = np.concatenate((fixed, samples)).astype(np.float32)
    expected = logits(inputs[None, :, :], weights(parameters[None, :]))[0]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])
    actual = np.concatenate(
        [session.run(["logits"], {"observation": row[None, :]})[0] for row in inputs]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)
    margins = np.abs(expected[:, 0] - expected[:, 1])
    decisive = margins > 1e-5
    np.testing.assert_array_equal(
        actual[decisive].argmax(axis=1), expected[decisive].argmax(axis=1)
    )
    near_ties = len(fixed) + np.argsort(margins[len(fixed) :], kind="stable")[:3]
    cases = []
    for index in [*range(len(fixed)), *near_ties.tolist()]:
        cases.append(
            {
                "observation": inputs[index].tolist(),
                "logits": actual[index].tolist(),
                "action": int(actual[index].argmax()),
            }
        )
    return float(np.abs(actual - expected).max()), cases


def evaluate(
    parameters: np.ndarray, seed: int, max_delay: int, prediction_ticks: int
) -> dict:
    result = {}
    ticks = WARMUP_TICKS + RECOVERY_TICKS
    for name, amplitude in [("nominal", 0.0), ("weak", WEAK_KICK), ("strong", STRONG_KICK)]:
        # The same held-out states and latency sequences make the kick the only changed input.
        rng = np.random.default_rng(seed)
        trials = make_trials(rng, EVALUATION_EPISODES, ticks, max_delay)
        trials.kicks[WARMUP_TICKS, ::2] = amplitude
        trials.kicks[WARMUP_TICKS, 1::2] = -amplitude
        _, survived = run_trials(parameters[None, :], trials, prediction_ticks)
        completed = int(np.count_nonzero(survived == ticks))
        result[name] = {
            "kick_rad_per_s": amplitude,
            "completed": completed,
            "trials": EVALUATION_EPISODES,
            "fraction": completed / EVALUATION_EPISODES,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/cartpole-policy"))
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--evaluation-seed", type=int, default=20261129)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--population", type=int, default=128)
    parser.add_argument("--max-delay-ticks", type=int, default=3)
    parser.add_argument("--prediction-ticks", type=int, default=2)
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.population < 16
        or args.max_delay_ticks < 1
        or args.prediction_ticks < 0
        or args.seed < 0
        or args.evaluation_seed < 0
        or args.seed == args.evaluation_seed
    ):
        parser.error(
            "need positive epoch/delay, a population >= 16, nonnegative prediction ticks "
            "and distinct nonnegative seeds"
        )

    parameters = train(
        np.random.default_rng(args.seed),
        args.epochs,
        args.population,
        args.max_delay_ticks,
        args.prediction_ticks,
    )
    recovery = evaluate(
        parameters, args.evaluation_seed, args.max_delay_ticks, args.prediction_ticks
    )
    model_bytes = export_policy(parameters).SerializeToString(deterministic=True)
    ort_error, oracle_cases = verify_logits(parameters, model_bytes)
    report = {
        "schema": "udoncl.cartpole-policy.v1",
        "training_seed": args.seed,
        "evaluation_seed": args.evaluation_seed,
        "epochs": args.epochs,
        "population": args.population,
        "tick_seconds": TICK_SECONDS,
        "observation_fields": ["cart_position", "cart_velocity", "pole_angle", "pole_angular_velocity"],
        "action_forces_n": [-ACTION_FORCE, ACTION_FORCE],
        "initial_force_n": 0,
        "inference_delay_ticks": [1, args.max_delay_ticks],
        "observation_prediction_ticks": args.prediction_ticks,
        "warmup_ticks": WARMUP_TICKS,
        "recovery_ticks": RECOVERY_TICKS,
        "held_out": recovery,
        "onnx_runtime_max_abs_error": ort_error,
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "oracle_cases": oracle_cases,
    }
    for name, metric in recovery.items():
        print(f"{name}_survival={metric['completed']}/{metric['trials']}")
    print(f"onnx_runtime_max_abs_error={ort_error:.3g}")
    if recovery["weak"]["fraction"] < 0.8 or recovery["nominal"]["fraction"] < 0.8:
        raise SystemExit("policy did not meet the held-out 80% recovery gate")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cartpole.onnx").write_bytes(model_bytes)
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"model={args.output / 'cartpole.onnx'}")


if __name__ == "__main__":
    main()
