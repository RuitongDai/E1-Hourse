"""Run the merged E1 payload policy in native MuJoCo with SDL or a fixed command."""

import argparse
import sys
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import yaml

from deploy.common.estimation.manager import Estimator, add_options
from deploy.common.config import load_control_config
from deploy.common.gamepad import Gamepad, GamepadDisconnected, monitor
from deploy.common.policy import DEFAULT_POLICY, Policy
from deploy.common.state_machine import Controller, State

from .robot import Robot

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "deploy/configs/control.yaml"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", type=Path, default=DEFAULT_POLICY, help="P1 + P2 combined export directory"
    )
    parser.add_argument("--payload", type=float, default=0.0, help="Simulated physical mass in kg (0 to 80)")
    add_options(parser)
    parser.add_argument(
        "--policy-mass", type=float, help="Override the fixed policy input in kg (simulation only)"
    )
    parser.add_argument("--config", type=Path, default=CONTROL)
    parser.add_argument(
        "--headless", action="store_true", help="No viewer. Defaults to automatic standing and A"
    )
    parser.add_argument(
        "--duration", type=float, help="Total seconds including standing (automatic default 12)"
    )
    parser.add_argument(
        "--estimate-print-interval",
        type=float,
        default=1.0,
        help="Print the current GRU estimate during locomotion every N seconds",
    )
    parser.add_argument("--gamepad-index", type=int)
    parser.add_argument("--gamepad-debug", action="store_true")
    parser.add_argument("--record", type=Path, help="New .npz file with state, motion and policy data")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--test-gamepad", action="store_true")
    group.add_argument("--validate-policy-only", action="store_true")
    group.add_argument(
        "--command",
        nargs=3,
        type=float,
        metavar=("VX", "VY", "WZ"),
        help="Automatic X, then A with a fixed command, no gamepad",
    )
    group.add_argument("--pd-only", action="store_true", help="Automatic X, hold STANDBY without A")
    args = parser.parse_args(argv)
    if args.policy_mass is not None and args.estimator != "fixed":
        parser.error("--policy-mass is only valid with fixed")
    if not 0 <= args.payload <= 80:
        parser.error("Physical payload must be in [0,80] kg")
    if args.duration is not None and not (0 < args.duration < np.inf):
        parser.error("--duration must be positive and finite")
    if not 0 < args.estimate_print_interval < np.inf:
        parser.error("--estimate-print-interval must be positive and finite")
    if args.record and (args.record.suffix != ".npz" or args.record.exists()):
        parser.error("--record requires a new .npz file")
    return args


class Simulation:
    def __init__(self, policy, config, actual_mass=None, estimator=None, estimate_print_interval=1.0):
        if estimator is not None and actual_mass is None:
            raise ValueError("Automatic mode needs a separate simulated load")
        self.controller = Controller(policy, config, estimator)
        self.robot = Robot(policy, actual_mass)
        self.estimate_print_steps = max(1, round(estimate_print_interval / policy.dt))
        self.last_estimate_print_step = -self.estimate_print_steps
        self.steps = 0
        self.policy_steps = 0
        self.min_height = np.inf
        self.records = []

    def tick(self, request, events, record=False):
        c, robot = self.controller, self.robot
        previous = c.state
        # Back resets the virtual world only. B always takes precedence.
        if "reset" in events and "exit" not in events:
            robot.reset()
            c.reset()
            print("[STATE] IDLE (reset)")
            return
        feedback = robot.feedback()
        was_ready = c.ready
        target = c.tick(feedback, request, events)
        if c.estimator is not None and not was_ready and c.ready:
            print(f"[ESTIMATE] ready {c.policy.mass:.2f} kg")
            self.last_estimate_print_step = self.steps
        if previous == State.STANDBY and c.state == State.STANDBY and "start" in events:
            print("[ESTIMATE] Wait for stable standing and press A again")
        if c.state != previous:
            print(f"[STATE] {c.state.value}")
        elif "start" in events and c.state != State.LOCOMOTION and previous != State.STANDBY:
            print("[GAMEPAD] Press X and wait for STANDBY before pressing A")
        if target is None:
            return
        if (
            c.estimator is not None
            and c.ready
            and c.state == State.LOCOMOTION
            and self.steps - self.last_estimate_print_step >= self.estimate_print_steps
        ):
            print(
                f"[ESTIMATE] locomotion policy_mass={c.policy.mass:.2f} kg "
                f"raw={c.estimator.raw:.2f} kg"
            )
            self.last_estimate_print_step = self.steps
        if record:
            # All samples are pre-step so observation and measured state share a timestamp.
            self.records.append(
                {
                    "time_s": self.steps * c.policy.dt,
                    "policy_mass_kg": c.policy.mass,
                    "raw_estimate_kg": c.estimator.raw if c.estimator is not None and c.ready else np.nan,
                    "estimate_ready": c.ready,
                    "feedforward": target[1].copy(),
                    "state": c.state.value,
                    "command": c.command.copy(),
                    "base_pose": robot.data.qpos[:7].copy(),
                    "base_velocity": robot.body_velocity(),
                    "gyro": feedback[0],
                    "q": feedback[2],
                    "dq": feedback[3],
                    "target": target[0].copy(),
                    "obs": c.policy.obs.copy(),
                    "raw_actions": c.policy.history.copy(),
                }
            )
        robot.step(*target, damping=c.state == State.DAMPING)
        self.steps += 1
        self.policy_steps += int(c.state == State.LOCOMOTION)
        self.min_height = min(self.min_height, robot.data.qpos[2])

    def save(self, path):
        if path and self.records:
            path.parent.mkdir(parents=True, exist_ok=True)
            columns = {name: np.stack([row[name] for row in self.records]) for name in self.records[0]}
            with path.open("xb") as stream:
                np.savez_compressed(
                    stream,
                    joint_names=self.controller.policy.names,
                    payload_kg=self.robot.actual_mass,
                    estimator=self.controller.estimator.method if self.controller.estimator else "fixed",
                    **columns,
                )
            print(f"[RECORD] {path} ({len(self.records)} frames)")


def run(args, policy, config, index, estimator):
    sim = Simulation(policy, config, args.payload, estimator, args.estimate_print_interval)
    c, robot = sim.controller, sim.robot
    automatic = args.headless or args.command is not None or args.pd_only
    requested = c.check_command(args.command or [0, 0, 0])
    duration = args.duration or (12.0 if automatic else np.inf)
    print(
        f"[MUJOCO] actual={robot.actual_mass:g} kg | {args.estimator} | {1 / robot.model.opt.timestep:g} Hz solver | {1 / policy.physics_dt:g} Hz PD | {1 / policy.dt:g} Hz policy"
    )
    print("[STATE] IDLE")
    with ExitStack() as stack:
        pad = None if automatic else stack.enter_context(Gamepad(index, config["deadzone"]))
        viewer = None
        if not args.headless:
            import glfw
            from mujoco import viewer as mj_viewer

            # Check before launch_passive starts a thread that can fail before returning a handle.
            if not glfw.init():
                raise RuntimeError("No GLFW display. Run on a desktop or pass --headless.")
            viewer = stack.enter_context(
                mj_viewer.launch_passive(robot.model, robot.data, show_left_ui=False, show_right_ui=False)
            )
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 2.7, -20, 135
        start = deadline = time.monotonic()
        frame = 0
        try:
            while c.state != State.EXIT and (viewer is None or viewer.is_running()):
                elapsed = frame * policy.dt if automatic else time.monotonic() - start
                if elapsed >= duration - 1e-9:
                    break
                if pad is not None:
                    try:
                        axes, events = pad.read()
                    except GamepadDisconnected:
                        sim.tick(np.zeros(3), {"exit"})
                        raise
                    request = c.commands.gamepad(axes)
                else:
                    events = set()
                    if c.state == State.IDLE:
                        events.add("stand")
                    elif c.state == State.STANDBY and c.ready and not args.pd_only:
                        events.add("start")
                    request = requested
                with viewer.lock() if viewer else nullcontext():
                    sim.tick(request, events, bool(args.record))
                    if viewer:
                        viewer.cam.lookat[:] = robot.data.qpos[:3]
                    if args.gamepad_debug and (events or frame % 10 == 0):
                        print(
                            f"[CONTROL] {c.state.value} policy_mass={policy.mass:.2f} kg cmd={c.command.round(3)} v={robot.body_velocity().round(3)}"
                        )
                if viewer:
                    viewer.sync()
                frame += 1
                if viewer or pad:
                    deadline = max(deadline + policy.dt, time.monotonic())
                    time.sleep(max(0, deadline - time.monotonic()))
        finally:
            sim.save(args.record)
    z_min = sim.min_height if sim.steps else robot.data.qpos[2]
    print(
        f"[RESULT] state={c.state.value} time={sim.steps * policy.dt:.2f}s policy_steps={sim.policy_steps} "
        f"policy_mass={policy.mass:.2f}kg xyz={robot.data.qpos[:3].round(3)} min_height={z_min:.3f}m"
    )


def main(argv=None):
    args = parse_args(argv)
    config = load_control_config(args.config, "sim2sim")
    index = config["gamepad_index"] if args.gamepad_index is None else args.gamepad_index
    if index < 0 or not 0 <= config["deadzone"] < 1:
        raise ValueError("Expected a nonnegative gamepad index and deadzone in [0,1)")
    if args.test_gamepad:
        with Gamepad(index, config["deadzone"]) as pad:
            monitor(pad, args.duration or 0)
        return
    if not (args.policy / "policy_config.yaml").is_file():
        raise ValueError(
            f"Missing {args.policy}/policy_config.yaml. Export P1 + P2 or specify --policy DIRECTORY."
        )
    fixed = args.payload if args.policy_mass is None else args.policy_mass
    policy = Policy(args.policy, fixed if args.estimator == "fixed" else 0.0)
    estimator = (
        None if args.estimator == "fixed" else Estimator(policy, args.estimator, args.estimation_config)
    )
    print(f"[POLICY] {args.policy} | {policy.input_size} -> 52 | ONNX Runtime CPU")
    if not args.validate_policy_only:
        run(args, policy, config, index, estimator)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, yaml.YAMLError) as error:
        sys.exit(f"[ERROR] {error}")
