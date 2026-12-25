"""E1 hardware client. Default: GRU estimation with gamepad control."""

import argparse
import json
import signal
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import yaml

from deploy.common.estimation.manager import Estimator, add_options
from deploy.common.config import load_control_config
from deploy.common.gamepad import Gamepad, monitor
from deploy.common.policy import DEFAULT_POLICY, Policy
from deploy.common.state_machine import Controller, State
from deploy.common.types import vector

from .recorder import Recorder, preview
from .safety import filter_events, positive

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "deploy/configs/robot.yaml"
CONTROL = ROOT / "deploy/configs/control.yaml"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    for flag in ("read-only", "monitor-imu", "shadow", "validate-policy-only", "test-gamepad", "control"):
        group.add_argument("--" + flag, dest="mode", action="store_const", const=flag)
    parser.set_defaults(mode="control")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--control-config", type=Path, default=CONTROL)
    parser.add_argument("--policy", type=Path, help="P1 + P2 combined export directory")
    add_options(parser)
    parser.add_argument("--payload", type=float, help="Policy input mass in kg")
    parser.add_argument("--duration", type=float, help="Seconds for IMU, shadow or gamepad test")
    parser.add_argument("--gamepad-index", type=int)
    parser.add_argument("--log", type=Path, help="New JSONL file")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--gamepad", action="store_true", help="Rehearse X/A/Y/B without writing (--shadow)")
    inputs.add_argument(
        "--command",
        nargs=3,
        type=float,
        metavar=("VX", "VY", "WZ"),
        help="Fixed policy input for read-only or shadow mode",
    )
    args = parser.parse_args(argv)
    # Diagnostic modes do not have a continuous policy loop. Keep them usable
    # when the deployment default is neural estimation.
    if args.mode in ("read-only", "monitor-imu", "test-gamepad"):
        args.estimator = "fixed"
    args.policy = args.policy or DEFAULT_POLICY
    if args.estimator != "fixed":
        if args.mode not in ("shadow", "validate-policy-only", "control"):
            parser.error("Automatic estimation needs continuous feedback or offline validation.")
        if args.payload is not None:
            parser.error("Do not pass --payload with automatic estimation")
    if args.payload is None:
        args.payload = 0.0
    if args.command is not None and args.mode not in ("read-only", "shadow"):
        parser.error("--command requires --read-only or --shadow")
    if args.gamepad and args.mode != "shadow":
        parser.error("--gamepad requires --shadow. Control always uses a gamepad.")
    if args.duration is not None and (
        not 0 < args.duration < np.inf or args.mode not in ("shadow", "monitor-imu", "test-gamepad")
    ):
        parser.error("--duration requires a positive finite value and a continuous read or test mode")
    if args.log and args.mode in ("test-gamepad", "validate-policy-only"):
        parser.error("--log requires a feedback mode")
    return args


def show(row):
    if "q" not in row:
        print("[IMU]", json.dumps(row, ensure_ascii=False))
        return
    if "estimator" in row:
        print(f"[{row['estimator']}] ready={row['estimate_ready']} policy_mass={row['payload_kg']:.2f} kg")
    print(
        f"[{row['state']}] stamps={row['stamps']} cmd={np.round(row['command'], 3)} "
        f"gravity={np.round(row['gravity'], 3)} max_error_rad={row.get('max_error_rad', 0):.3f} "
        f"clipped={sum(len(v.get('clipped_indices', [])) for v in row['modules'].values())}"
    )


def run(args, robot, controller, pad, output, recorder):
    policy = robot.policy
    period = recorder.period
    duration = args.duration or {"shadow": 30.0, "monitor-imu": 5.0}.get(args.mode, np.inf)
    fixed = vector(args.command or [0, 0, 0], 3, "command")
    if controller is not None:
        fixed = controller.check_command(fixed)
    start = deadline = next_print = time.monotonic()
    while time.monotonic() - start < duration:
        tick = time.monotonic()
        events = set()
        if pad:
            axes, events = pad.read()
            if "exit" in events:
                controller.reset()
                break
        feedback, row = robot.read()
        if policy:
            gyro, gravity, q, dq = feedback
            estimator = controller.estimator
            was_ready = controller.ready
            if pad:
                previous = controller.state
                gated = filter_events(events, row["advanced"], gravity, previous != State.IDLE)
                if events - gated - {"reset"}:
                    print("[GAMEPAD] Input blocked by feedback or attitude checks")
                targets = controller.tick(feedback, controller.commands.gamepad(axes), gated)
                row.update(state=controller.state.value, command=controller.command.tolist())
                if "start" in gated and previous == controller.state == State.STANDBY:
                    print("[ESTIMATE] Wait for a stable estimate and press A again")
                if previous != controller.state:
                    print(f"[STATE] {controller.state.value}")
            else:
                # Without a gamepad only observe standing. The home target is assumed, never issued.
                if estimator is not None:
                    if row["advanced"]:
                        estimator.standby(feedback)
                    else:
                        estimator.reset()
                    policy.set_mass(estimator.kg)
                if controller.ready:
                    targets = policy.infer(gyro, gravity, fixed, q, dq)
                    row.update(state="INFERENCE", command=fixed.tolist())
                else:
                    targets = None
                    policy.reset()
                    row.update(state="WAIT_STAND", command=[0.0, 0.0, 0.0])
            row.update(payload_kg=policy.mass)
            if estimator is not None:
                row.update(
                    estimator=estimator.method, estimate_ready=controller.ready, raw_estimate_kg=estimator.raw
                )
                if not was_ready and controller.ready:
                    print(f"[ESTIMATE] ready {policy.mass:.2f} kg")
            if targets is not None:
                preview(robot, row, *targets)
                if estimator is not None and controller.state == State.LOCOMOTION:
                    # Estimate from the position actually requested after device-limit clipping.
                    estimator.last = (np.asarray(row["mapped_target"]), targets.feedforward)
                if output is not None:
                    try:
                        output.send(row, controller.state == State.DAMPING, tick)
                    except (OSError, RuntimeError, ValueError) as exc:
                        # Stop issuing targets before doing any potentially blocking file I/O.
                        output.close()
                        row["error"] = str(exc)
                        recorder.add(tick, row)
                        raise
        if tick >= next_print:
            show(row)
            next_print = tick + (0.1 if policy is None else 1.0)
        recorder.add(tick, row)
        if args.mode == "read-only":
            for module, mapping in robot.mappings.items():
                print(
                    f"[{module}] sdk_order={robot.settings['sdk_order']} policy_indices={mapping.ids} "
                    f"sign={mapping.sign} clipped={row['modules'][module]['clipped_indices']}"
                )
            for key in ("q", "dq", "gyro", "target", "feedforward"):
                print(f"{key}={np.round(row[key], 4)}")
            break
        deadline = max(deadline + period, time.monotonic())
        time.sleep(max(0.0, min(deadline, start + duration) - time.monotonic()))


def main(argv=None):
    args = parse_args(argv)
    cfg = load_control_config(args.control_config, "real")
    index = cfg["gamepad_index"] if args.gamepad_index is None else args.gamepad_index
    if index < 0 or not 0 <= cfg["deadzone"] < 1:
        raise ValueError("Invalid gamepad index or deadzone")
    if args.mode == "test-gamepad":
        with Gamepad(index, cfg["deadzone"]) as pad:
            monitor(pad, args.duration or 0)
        return
    writing = args.mode == "control"
    if (
        writing
        and (args.payload or args.estimator != "fixed")
        and cfg.get("feedforward_verified") is not True
    ):
        raise ValueError(
            "Loaded or automatic control requires verified position-mode feedforward. Use --shadow."
        )
    policy = controller = None
    if args.mode != "monitor-imu":
        policy = Policy(args.policy, args.payload)
        estimator = None
        if args.estimator != "fixed":
            estimator = Estimator(policy, args.estimator, args.estimation_config)
            print(f"[ESTIMATE] {args.estimator} | wait for stable STANDBY before A")
        controller = Controller(policy, cfg, estimator)
        print(
            f"[POLICY] {args.policy} | {policy.input_size} -> 52 | {policy.mass:g} kg | {1 / policy.dt:g} Hz"
        )
    if args.mode == "validate-policy-only":
        return
    if controller is not None and args.command is not None:
        controller.check_command(args.command)
    from .robot import Robot

    settings = yaml.safe_load(args.config.read_text())
    print(f"[MODE] {args.mode} | motor writes {'ENABLED via gamepad' if writing else 'OFF'}")
    with ExitStack() as stack:
        stream = None
        if args.log:
            args.log.parent.mkdir(exist_ok=True, parents=True)
            stream = stack.enter_context(args.log.open("x", encoding="utf-8"))
        pad = None
        if writing or args.gamepad:
            pad = stack.enter_context(Gamepad(index, cfg["deadzone"]))
            if pad.read()[1]:
                raise RuntimeError("Release gamepad buttons before startup")
        robot = stack.enter_context(Robot(settings, cfg, policy))
        period = policy.dt if policy else 0.02
        recorder = Recorder(stream, args.mode, positive(period, "period"))
        stack.callback(recorder.report)
        output = None
        if writing:
            from .control import MotorOutput

            old = signal.signal(signal.SIGTERM, signal.default_int_handler)
            stack.callback(signal.signal, signal.SIGTERM, old)
            output = MotorOutput(robot, cfg)
            stack.callback(output.close)
        run(args, robot, controller, pad, output, recorder)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, ImportError, yaml.YAMLError) as error:
        sys.exit(f"[ERROR] {error}")
