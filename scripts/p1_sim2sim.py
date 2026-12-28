"""Run a standalone E1 Flat Walk ONNX (89 -> 26) with MuJoCo and a gamepad."""

import argparse
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from deploy.common.gamepad import Gamepad, monitor

RUNS = ROOT / "logs/rsl_rl/e1_quadruped_flat"
MJCF = ROOT / "source/e1_hourse/assets/E1_Quadruped/mjcf"
TERMS = ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions", "gait_clock")
SLEW = np.array([1.0, 2.0, 3.0])  # vx, vy, yaw command change per second
STAND_SECONDS, RAMP_SECONDS = 2.0, 0.5


class RunLoader(yaml.SafeLoader):
    """Read the two extra sequence tags in Isaac Lab's saved env.yaml."""


for tag in ("tuple", "object/apply:builtins.slice"):
    RunLoader.add_constructor("tag:yaml.org,2002:python/" + tag, RunLoader.construct_sequence)


def expand(mapping, names):
    values = []
    for name in names:
        matches = [value for pattern, value in mapping.items() if re.fullmatch(pattern, name)]
        if len(matches) != 1:
            raise ValueError(f"Expected one training configuration match for {name}")
        values.append(matches[0])
    return np.asarray(values)


class Walk:
    def __init__(self, path, env_path):
        self.path = path
        self.env_path = env_path or path.parent.parent / "params/env.yaml"
        if not path.is_file() or path.suffix != ".onnx":
            raise ValueError(f"Expected a P1 ONNX file, got {path}")
        if not self.env_path.is_file():
            raise ValueError(f"Missing {self.env_path}. Use --env with this P1 run's params/env.yaml")
        env = yaml.load(self.env_path.read_text(), Loader=RunLoader)
        group = env["observations"]["policy"]
        terms = tuple(k for k, v in group.items() if isinstance(v, dict) and "func" in v)
        action = env["actions"]["joint_pos"]
        if terms != TERMS or not action["class_type"].endswith(":JointPositionAction"):
            raise ValueError("Expected Flat P1 with a gait clock and joint position actions")
        self.names = action["joint_names"]
        if not (len(self.names) == len(set(self.names)) == 26 and action["preserve_order"]
                and action["use_default_offset"]):
            raise ValueError("Expected 26 ordered joints with default position offsets")
        for term in ("joint_pos", "joint_vel"):
            asset = group[term]["params"]["asset_cfg"]
            if asset["joint_names"] != self.names or not asset["preserve_order"]:
                raise ValueError(f"{term} and actions have different joint orders")

        robot = env["scene"]["robot"]
        init = robot["init_state"]
        # Isaac Lab saves xyzw, while a MuJoCo free joint uses wxyz.
        self.start_pose = [*init["pos"], init["rot"][3], *init["rot"][:3]]
        self.home = expand(init["joint_pos"], self.names)
        self.dq0 = expand(init["joint_vel"], self.names)
        self.scale = expand(action["scale"], self.names)
        self.bounds = expand(action["clip"] or {".*": [-np.inf, np.inf]}, self.names).T
        drives = expand({pattern: drive for drive in robot["actuators"].values()
                         for pattern in drive["joint_names_expr"]}, self.names)
        self.kp, self.kd, self.limits = (
            np.array([drive[key] for drive in drives], dtype=float)
            for key in ("stiffness", "damping", "joint_effort_limit")
        )
        self.physics_dt = env["sim"]["dt"]
        self.substeps = env["sim"]["physics"]["num_substeps"]
        self.decimation = env["decimation"]
        self.dt = self.physics_dt * self.decimation
        ranges = env["commands"]["base_velocity"]["ranges"]
        self.ranges = np.array([ranges[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
        # Early Walk runs used the gait_clock function defaults without saving them.
        clock = group["gait_clock"]["params"]
        self.frequency = clock.get("frequency", 1.5)
        self.linear = clock.get("linear_threshold", 0.1)
        self.angular = clock.get("angular_threshold", 0.1)
        self.obs_scale = np.ones(89)
        self.low, self.high = np.full(89, -np.inf), np.full(89, np.inf)
        start = 0
        for name, size in zip(TERMS, (3, 3, 3, 26, 26, 26, 2), strict=True):
            term = group[name]
            end = start + size
            if term["scale"] is not None:
                self.obs_scale[start:end] = term["scale"]
            if term["clip"] is not None:
                self.low[start:end], self.high[start:end] = term["clip"]
            start = end

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            # ORT has different native exception classes for invalid graphs and missing external weights.
            raise ValueError(f"Cannot load {path}. Keep its .onnx.data next to it. {exc}") from exc
        for ports, width in ((self.session.get_inputs(), 89), (self.session.get_outputs(), 26)):
            if len(ports) != 1 or ports[0].shape != [1, width] or ports[0].type != "tensor(float)":
                raise ValueError("Expected one FP32 input [1,89] and output [1,26]")
        self.input_name = self.session.get_inputs()[0].name
        self.reset()

    def reset(self):
        self.step = 0
        self.previous = np.zeros(26)
        self.command = np.zeros(3)

    def observe(self, gyro, gravity, q, dq):
        clock = (0.0, 0.0)
        if np.linalg.norm(self.command[:2]) > self.linear or abs(self.command[2]) > self.angular:
            angle = math.tau * ((self.step * self.dt * self.frequency) % 1.0)
            clock = (math.sin(angle), math.cos(angle))
        raw = np.concatenate((gyro, gravity, self.command, q - self.home, dq - self.dq0, self.previous, clock))
        return (np.clip(raw, self.low, self.high) * self.obs_scale).astype(np.float32)

    def target(self, axes, gyro, gravity, q, dq):
        request = axes * np.where(axes < 0, -self.ranges[:, 0], self.ranges[:, 1])
        if np.linalg.norm(request[:2]) <= 0.2:
            request[:2] = 0
        self.command += np.clip(request - self.command, -SLEW * self.dt, SLEW * self.dt)
        obs = self.observe(gyro, gravity, q, dq)
        action = self.session.run(None, {self.input_name: obs[None]})[0][0]
        if not np.isfinite(action).all():
            raise RuntimeError("Non-finite P1 action")
        self.previous = action  # Raw output even during the transition from standing.
        alpha = min(1.0, self.step / math.ceil(RAMP_SECONDS / self.dt))
        self.step += 1
        target = np.clip(self.home + self.scale * action, *self.bounds)
        return self.home + alpha * (target - self.home)


def load_walk(path=None, env_path=None):
    if path is not None:
        return Walk(path, env_path)
    for run in sorted(RUNS.glob("*/exported"), reverse=True):
        exports = [p for p in run.glob("policy_*.onnx") if p.stem[7:].isdigit()]
        for candidate in sorted(exports, key=lambda p: int(p.stem[7:]), reverse=True):
            try:
                return Walk(candidate, None)
            except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
                print(f"[SKIP] {candidate}: {exc}", file=sys.stderr)
    raise ValueError(f"No compatible Flat P1 export in {RUNS}. Export the Walk actor with Isaac Lab play.")


def scene(policy, payload):
    # Optional physical ballast never enters the P1 observation.
    xml = MJCF / ("E1_Quadruped_payload.xml" if payload else "E1_Quadruped.xml")
    root = ET.parse(xml).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((MJCF / compiler.get("meshdir")).resolve()))
    if payload:
        inertia = root.find(".//body[@name='payload_link']/inertial")
        diagonal = np.fromstring(inertia.get("diaginertia"), sep=" ")
        diagonal *= payload / float(inertia.get("mass"))
        inertia.set("mass", str(payload))
        inertia.set("diaginertia", " ".join(map(str, diagonal)))
    ET.SubElement(root.find("worldbody"), "geom", name="floor", type="plane",
                  size="0 0 0.01", material="groundplane", conaffinity="1")
    for foot in root.findall(".//geom[@class='foot_capsule']"):
        ET.SubElement(root.find("contact"), "pair", geom1=foot.get("name"), geom2="floor",
                      solref="0.01 1", friction="0.8 0.8")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = policy.physics_dt / policy.substeps
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    return model


class Simulation:
    def __init__(self, policy, payload=0.0):
        self.policy = policy
        m = self.model = scene(policy, payload)
        self.data = mj.MjData(m)
        self.base = m.body("quadruped_base").id
        if (m.nq, m.nv, m.nu) != (33, 32, 26) or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE or m.jnt_bodyid[0] != self.base:
            raise ValueError("Expected the E1 free base followed by 26 hinge joints")
        joints = np.array([m.joint(n).id for n in policy.names])
        self.q_idx = m.jnt_qposadr[joints]
        self.dq_idx = m.jnt_dofadr[joints]
        motors = {joint: i for i, joint in enumerate(m.actuator_trnid[:, 0])}
        if set(motors) != set(joints) or not np.allclose(m.actuator_gear, [1, 0, 0, 0, 0, 0]):
            raise ValueError("Expected a direct motor per joint")
        self.motor_idx = np.array([motors[j] for j in joints])
        if not np.allclose(m.actuator_ctrlrange[self.motor_idx], np.column_stack((-policy.limits, policy.limits))):
            raise ValueError("Training and MJCF torque limits differ")
        self.reset()

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = self.policy.start_pose
        self.data.qpos[self.q_idx] = self.policy.home
        self.data.qvel[self.dq_idx] = self.policy.dq0
        mj.mj_forward(self.model, self.data)
        self.policy.reset()
        self.state = "IDLE"

    def tick(self, axes, events):
        p, d = self.policy, self.data
        if "exit" in events:
            self.state = "EXIT"
            return
        if "reset" in events:
            self.reset()
            return
        if "damp" in events:
            self.state = "DAMPING"
            p.reset()
        elif "stand" in events:
            self.state = "STANDING"
            self.start = d.qpos[self.q_idx].copy()
            self.stand_step = 0
            p.reset()
        elif "start" in events and self.state == "STANDBY":
            self.state = "LOCOMOTION"
            p.reset()

        if self.state == "IDLE":
            return
        target = p.home
        if self.state == "STANDING":
            self.stand_step += 1
            progress = self.stand_step / math.ceil(STAND_SECONDS / p.dt)
            target = self.start + 0.5 * (1 - math.cos(math.pi * progress)) * (p.home - self.start)
            if progress >= 1:
                self.state = "STANDBY"
        elif self.state == "LOCOMOTION":
            gravity = -d.xmat[self.base].reshape(3, 3)[2]
            target = p.target(axes, d.qvel[3:6], gravity, d.qpos[self.q_idx], d.qvel[self.dq_idx])

        for _ in range(p.decimation):
            tau = -p.kd * d.qvel[self.dq_idx]
            if self.state != "DAMPING":
                tau += p.kp * (target - d.qpos[self.q_idx])
            d.ctrl[self.motor_idx] = np.clip(tau, -p.limits, p.limits)
            mj.mj_step(self.model, d, nstep=p.substeps)
        mj.mj_forward(self.model, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or any(w.number for w in d.warning):
            raise RuntimeError("Invalid MuJoCo state or solver warning")


def run(sim, index):
    import glfw
    from mujoco import viewer

    if not glfw.init():
        raise RuntimeError("No GLFW display. Run P1 Sim2Sim on a desktop.")
    with Gamepad(index, 0.08) as pad, viewer.launch_passive(
        sim.model, sim.data, show_left_ui=False, show_right_ui=False
    ) as window:
        window.cam.distance, window.cam.elevation, window.cam.azimuth = 2.7, -20, 135
        deadline = time.monotonic()
        print("[STATE] IDLE")
        while window.is_running():
            axes, events = pad.read()
            before = sim.state
            with window.lock():
                sim.tick(axes, events)
                window.cam.lookat[:] = sim.data.qpos[:3]
            if sim.state != before:
                print(f"[STATE] {sim.state}")
            if sim.state == "EXIT":
                return
            window.sync()
            deadline = max(deadline + sim.policy.dt, time.monotonic())
            time.sleep(max(0, deadline - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, help="Flat exported/policy_N.onnx (default: latest compatible)")
    parser.add_argument("--env", type=Path, help="Matching params/env.yaml if the ONNX was moved")
    parser.add_argument("--payload", type=float, default=0.0, help="Physical ballast in kg only (0 to 80)")
    parser.add_argument("--gamepad-index", type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--test-gamepad", action="store_true")
    modes.add_argument("--validate-policy-only", action="store_true", help="Check ONNX and MJCF without a window")
    args = parser.parse_args()
    if args.env and not args.policy:
        parser.error("--env requires --policy")
    if not 0 <= args.payload <= 80 or args.gamepad_index < 0:
        parser.error("Expected payload in [0,80] kg and a nonnegative gamepad index")
    if args.test_gamepad:
        with Gamepad(args.gamepad_index, 0.08) as pad:
            monitor(pad)
        return
    p = load_walk(args.policy, args.env)
    print(f"[P1] {p.path} | 89 -> 26 | {1/p.dt:g} Hz | {args.payload:g} kg")
    print(f"[CONFIG] {p.env_path} | gait {p.frequency:g} Hz")
    sim = Simulation(p, args.payload)
    if args.validate_policy_only:
        p.target(np.zeros(3), np.zeros(3), [0, 0, -1], p.home, p.dq0)
        print("[OK] P1 inference and MuJoCo joint mapping")
        return
    run(sim, args.gamepad_index)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, KeyError, yaml.YAMLError) as exc:
        sys.exit(f"[ERROR] {exc}")
