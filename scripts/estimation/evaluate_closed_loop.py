"""Compare the same combined policy and command under different payload information in native MuJoCo."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from deploy.common.estimation.manager import DEFAULT_CONFIG, Estimator
from deploy.common.policy import Policy
from deploy.common.state_machine import Controller, State
from deploy.sim2sim.main import CONTROL, DEFAULT_POLICY
from deploy.sim2sim.robot import Robot


def trial(policy, cfg, est, actual, hint, command, duration, seed):
    policy.set_mass(hint)
    robot = Robot(policy, actual)
    c = Controller(policy, cfg, est)
    rng = np.random.default_rng(seed)
    # Seed zero is the nominal plant. Other seeds pair identical perturbations across methods.
    bias = rng.normal(0, 0.00045, 26) if seed else 0.0
    gain = rng.uniform(0.95, 1.05) if seed else 1.0
    robot.stiffness *= gain

    def step(events):
        gyro, g, q, dq = robot.feedback()
        feedback = (gyro, g, q + bias, dq)
        targets = c.tick(feedback, command, events)
        robot.step(*targets)
        return robot.data.qpos[2] > 0.40 and -robot.feedback()[1][2] > 0.5

    results = []
    status = "complete"
    for i in range(c.stand_steps + round(1.4 / policy.dt)):
        if not step({"stand"} if i == 0 else set()):
            status = "fell_standing"
            break
    if status == "complete" and not c.ready:
        status = "not_ready"
    initial = policy.mass
    start = robot.data.qpos[:2].copy()
    if status == "complete":
        for t in range(round(duration / policy.dt)):
            ok = step({"start"} if t == 0 else set())
            if c.state != State.LOCOMOTION:
                status = "not_ready"
                break
            delta = robot.body_velocity()[:2] - c.command[:2]
            results.append(
                (
                    policy.mass,
                    delta @ delta,
                    (robot.data.qvel[5] - c.command[2]) ** 2,
                    robot.data.qpos[2],
                    np.linalg.norm(robot.data.qvel[3:5]),
                )
            )
            if not ok:
                status = "fell"
                break
    dx, dy = robot.data.qpos[:2] - start
    row = {
        "status": status,
        "steps": len(results),
        "gain": gain,
        "initial_kg": initial,
        "final_kg": policy.mass,
        "dx_m": dx,
        "dy_m": dy,
    }
    if results:
        mass, v, yaw, h, tilt = np.array(results).T
        row.update(
            mean_kg=mass.mean(),
            mae_kg=np.abs(mass - actual).mean(),
            p95_kg=np.percentile(np.abs(mass - actual), 95),
            velocity_rmse=np.sqrt(v.mean()),
            yaw_rmse=np.sqrt(yaw.mean()),
            height_min_m=h.min(),
            height_mean_m=h.mean(),
            roll_pitch_rate_rms=np.sqrt(np.mean(tilt**2)),
        )
    return row


def main(sensitivity=False):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    ap.add_argument("--payloads", nargs="+", type=float, default=list(range(0, 81, 10)))
    ap.add_argument("--command", nargs=3, type=float, default=[0.4, 0, 0])
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    if sensitivity:
        group = ap.add_mutually_exclusive_group()
        group.add_argument("--errors", nargs="+", type=float)
        group.add_argument("--policy-masses", nargs="+", type=float)
    else:
        ap.add_argument(
            "--methods",
            nargs="+",
            choices=["oracle", "static", "neural", "hybrid", "zero"],
            default=["oracle", "static", "neural", "hybrid"],
        )
        ap.add_argument("--estimation-config", type=Path, default=DEFAULT_CONFIG)
    kind = "sensitivity" if sensitivity else "closed_loop"
    ap.add_argument("--output", type=Path, default=Path("outputs/estimation") / kind)
    args = ap.parse_args()
    cfg = yaml.safe_load(CONTROL.read_text())
    if (
        not 0.02 <= args.duration <= 300
        or min(args.seeds) < 0
        or not np.all(np.abs(args.command) <= cfg["command_limit"])
    ):
        ap.error("Check duration, command and seed")
    masses = args.payloads + ((args.policy_masses or []) if sensitivity else [])
    if any(not 0 <= k <= 80 for k in masses):
        ap.error("Mass must be in [0,80]")
    policy = Policy(args.policy, 0)
    Controller(policy, cfg).check_command(np.asarray(args.command))
    methods = ["fixed"] if sensitivity else args.methods
    estimators = {
        m: Estimator(policy, m, args.estimation_config)
        for m in methods
        if m not in ("fixed", "oracle", "zero")
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    with (args.output / "results.csv").open("x") as f:
        writer = None
        for seed in args.seeds:
            for kg in args.payloads:
                for method in methods:
                    hints = [kg if method == "oracle" else 0.0]
                    if sensitivity:
                        hints = (
                            [kg + e for e in args.errors if 0 <= kg + e <= 80]
                            if args.errors
                            else (args.policy_masses or list(range(0, 81, 10)))
                        )
                    for hint in hints:
                        row = {"seed": seed, "actual_kg": kg, "method": method}
                        row.update(
                            trial(
                                policy,
                                cfg,
                                estimators.get(method),
                                kg,
                                hint,
                                args.command,
                                args.duration,
                                seed,
                            )
                        )
                        if writer is None:
                            metrics = [
                                "mean_kg",
                                "mae_kg",
                                "p95_kg",
                                "velocity_rmse",
                                "yaw_rmse",
                                "height_min_m",
                                "height_mean_m",
                                "roll_pitch_rate_rms",
                            ]
                            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys([*row, *metrics])))
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()
                print(kind, seed, kg)
        if writer is None:
            raise ValueError("No valid payload and policy pairs")


if __name__ == "__main__":
    main()
