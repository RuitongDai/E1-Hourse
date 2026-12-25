"""Generate complete independent MuJoCo episodes with mismatched policy mass, one file per episode."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

# Keep direct `python scripts/estimation/collect_data.py` execution equivalent
# to `python -m scripts.estimation.collect_data` from the repository root.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.common.estimation.features import features, signature
from deploy.common.policy import Policy
from deploy.common.state_machine import Controller, State
from deploy.sim2sim.main import CONTROL, DEFAULT_POLICY
from deploy.sim2sim.robot import Robot


def episode(policy, config, rng, kg, hint, seconds, perturb, static):
    policy.set_mass(hint)
    robot = Robot(policy, actual_mass=kg)
    controller = Controller(policy, config)
    # Disturb the plant, keeping estimator and reference action parameters unchanged.
    gain = rng.uniform(1 - perturb, 1 + perturb)
    robot.stiffness *= gain
    robot.model.geom_friction[:, 0] *= rng.uniform(0.85, 1.15)
    robot.model.pair_friction[:, :2] *= rng.uniform(0.85, 1.15)
    robot.model.dof_damping[robot.dq_idx] *= rng.uniform(0.8, 1.2)
    bias = rng.normal(0, 0.00045, 26)
    last = (policy.default_joint_positions, np.zeros(26))
    xs = []
    moving = []
    # Start at the home target, as in the automatic Sim2Sim startup.
    controller._enter(State.STANDBY)
    request = np.zeros(3)
    stand = 80
    horizon = stand + (0 if static else round(seconds / policy.dt))
    for t in range(horizon):
        gyro, gravity, q, dq = robot.feedback()
        feedback = (
            gyro + rng.normal(0, 0.002, 3),
            gravity + rng.normal(0, 0.001, 3),
            q + bias + rng.normal(0, 0.00025, 26),
            dq + rng.normal(0, 0.003, 26),
        )
        if t >= stand and (t - stand) % 100 == 0:
            request = rng.choice(
                [
                    [0.4, 0, 0],
                    [0.4, 0, 0],
                    [0.8, 0, 0],
                    [-0.4, 0, 0],
                    [0, 0.3, 0],
                    [0, -0.3, 0],
                    [0, 0, 0.5],
                    [0, 0, -0.5],
                    [0, 0, 0],
                    [0.4, 0, 0.3],
                    [0.4, 0, -0.3],
                ]
            )
        target = controller.tick(feedback, request, {"start"} if t == stand else set())
        if t >= 30:
            xs.append(features(feedback, controller.command, *last))
            moving.append(t >= stand)
        last = target
        robot.step(*target)
        if robot.data.qpos[2] < 0.40 or -gravity[2] < 0.5:
            break
    return {
        "x": np.array(xs),
        "moving": np.array(moving),
        "actual_mass": kg,
        "policy_mass": hint,
        "gain": gain,
        "complete": len(xs) == horizon - 30,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["static", "dynamic"], default="dynamic")
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--seed", type=int, default=710)
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--gain-jitter", type=float, default=0.05)
    ap.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.episodes < 10 or not 0 <= args.gain_jitter < 1 or not 0.5 <= args.duration <= 60 or args.seed < 0:
        ap.error(
            "Expected at least 10 episodes, gain jitter in [0,1), duration in [0.5,60] s and nonnegative seed"
        )
    policy = Policy(args.policy, 0)
    root = args.output or Path("outputs/estimation/datasets") / (args.mode + "_v1")
    root.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(CONTROL.read_text())
    meta = {
        "signature": signature(policy),
        "mode": args.mode,
        "seed": args.seed,
        "duration": args.duration,
        "gain_jitter": args.gain_jitter,
        "episodes": args.episodes,
        "backend": "mujoco",
    }
    for i in range(args.episodes):
        split = {8: "validation", 9: "test"}.get(i % 10, "train")
        folder = root / split
        folder.mkdir(exist_ok=True)
        rng = np.random.default_rng([args.seed, i])
        kg = (
            float(rng.choice([0.0, policy.max_mass]))
            if rng.random() < 0.2
            else rng.uniform(0, policy.max_mass)
        )
        # Mix independent masses with errors near the expected operating region.
        hint = (
            rng.uniform(0, policy.max_mass)
            if rng.random() < 0.45
            else float(np.clip(kg + rng.uniform(-22, 22), 0, policy.max_mass))
        )
        data = episode(policy, config, rng, kg, hint, args.duration, args.gain_jitter, args.mode == "static")
        np.savez_compressed(folder / f"episode_{i:06d}.npz", episode_id=i, **data)
        if (i + 1) % 20 == 0:
            print("episodes", i + 1)
    (root / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(root)


if __name__ == "__main__":
    main()
