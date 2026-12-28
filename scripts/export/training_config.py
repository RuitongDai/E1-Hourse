"""Read Isaac Lab's saved run without importing a simulator or constructing YAML objects."""

import math
import re
from pathlib import Path

import yaml

if __package__:
    from .combined_policy import sha256
else:
    from combined_policy import sha256


class RunLoader(yaml.SafeLoader):
    pass


# Isaac Lab serializes tuples and unused index slices with explicit Python tags.
for tag in ("tuple", "object/apply:builtins.slice"):
    RunLoader.add_constructor("tag:yaml.org,2002:python/" + tag, RunLoader.construct_sequence)


def expand(mapping, names):
    values = []
    for joint in names:
        matches = [value for pattern, value in mapping.items() if re.fullmatch(pattern, joint)]
        if len(matches) != 1:
            raise ValueError(f"Expected one training parameter match for {joint}, got {len(matches)}")
        values.append(matches[0])
    return values


ROOT = Path(__file__).resolve().parents[2]


def resolve_nominal(action, nominal=None):
    """Recover the P1 used for this P2 run, including runs copied from a training container."""
    if nominal is not None:
        path = Path(nominal)
    else:
        saved = action.get("nominal_policy_path")
        if not saved:
            raise ValueError("No P1 path in params/env.yaml. Specify the original TorchScript file with --nominal.")
        path = ROOT / saved
        if not path.is_file():
            # The original checkout may have been mounted at /workspace/E1-Hourse.
            for parent in path.parents:
                if parent.name in ("source", "logs"):
                    path = ROOT / path.relative_to(parent.parent)
                    break
    if not path.is_file():
        raise FileNotFoundError(f"P1 not found at {path}. Use --nominal to specify the original TorchScript file.")
    if sha256(path) != action["nominal_policy_sha256"]:
        raise ValueError(f"P1 SHA-256 differs from the frozen actor used for this run: {path}. "
                         "Use --nominal with the original TorchScript file.")
    return path.resolve()


def training_config(checkpoint, nominal=None, residual_type=None):
    params = checkpoint.parent / "params"
    agent = yaml.load((params / "agent.yaml").read_text(), Loader=RunLoader)
    env = yaml.load((params / "env.yaml").read_text(), Loader=RunLoader)
    actor = agent["actor"]
    if (actor["class_name"] != "MLPModel" or actor["activation"] != "elu"
            or actor["obs_normalization"] or agent["clip_actions"] is not None):
        raise ValueError("Expected the unnormalized P2 ELU actor with raw, unclipped actions")
    action = env["actions"]["joint_pos"]
    class_type = action["class_type"]
    if class_type.endswith(":PayloadResidualAction"):
        actual_residual_type = "torque"
    elif class_type.endswith(":PayloadPositionResidualAction"):
        actual_residual_type = "position"
    else:
        raise ValueError("Expected the E1 P2 torque or position residual task")
    if residual_type is not None and residual_type != actual_residual_type:
        raise ValueError(f"Expected the E1 P2 {residual_type} residual task, got {actual_residual_type}")
    names = action["joint_names"]
    if not (len(set(names)) == len(names) == 26 and action["preserve_order"] and action["use_default_offset"]):
        raise ValueError("Expected 26 ordered joints and default position offsets")
    nominal = resolve_nominal(action, nominal)
    group = env["observations"]["policy"]["payload"]["params"]["nominal"]
    expected = ["base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions", "gait_clock"]
    if [k for k, v in group.items() if isinstance(v, dict) and "func" in v] != expected:
        raise ValueError("Unexpected P1 observation order")
    for key in ("joint_pos", "joint_vel"):
        asset = group[key]["params"]["asset_cfg"]
        if asset["joint_names"] != names or not asset["preserve_order"]:
            raise ValueError(f"{key} does not match the action joint order")
    robot = env["scene"]["robot"]
    drives = expand({pattern: drive for drive in robot["actuators"].values()
                     for pattern in drive["joint_names_expr"]}, names)
    if any(not d["class_type"].endswith(":IdealPDActuator")
           or d["actuator_effort_limit"] != d["joint_effort_limit"] for d in drives):
        raise ValueError("Expected explicit PD with matching solver and actuator torque limits")
    limits = [d["joint_effort_limit"] for d in drives]
    if any(not math.isfinite(x) or x <= 0 for x in limits):
        raise ValueError("Invalid torque limits")
    mass = action["max_payload_mass"]
    factor_key = "residual_torque_scale" if actual_residual_type == "torque" else "residual_position_scale"
    factor = action[factor_key]
    if not (math.isfinite(mass) and mass > 0 and 0 <= factor <= 1):
        raise ValueError("Invalid payload normalization or compensation scale")
    observation = {}
    start = 0
    for name, width in zip(expected, (3, 3, 3, 26, 26, 26, 2), strict=True):
        term = group[name]
        label = "last_nominal_action" if name == "actions" else name
        observation[label] = dict(indices=[start, start + width], scale=term["scale"], clip=term["clip"])
        start += width
    clock = group["gait_clock"]["params"]
    if clock != env["observations"]["critic"]["gait_clock"]["params"] or clock["command_name"] != "base_velocity":
        raise ValueError("Actor and critic gait clock settings must match")
    if not (0 < clock["frequency"] < math.inf and 0 <= clock["linear_threshold"] < math.inf
            and 0 <= clock["angular_threshold"] < math.inf):
        raise ValueError("Invalid gait clock frequency or thresholds")
    ranges = env["commands"]["base_velocity"]["ranges"]
    observation["last_payload_action"] = dict(indices=[start, start + 26], scale=1., clip=None)
    observation["mass_ratio"] = dict(indices=[start + 26, start + 27], scale=1. / mass, clip=[0., mass])
    dt = env["sim"]["dt"]
    decimation = env["decimation"]
    return {
        "source": {
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
            "nominal": str(nominal), "nominal_sha256": action["nominal_policy_sha256"],
            "payload_hidden_dims": actor["hidden_dims"],
        },
        "policy": {
            "dtype": "float32", "input_name": "obs", "input_shape": [1, start + 27],
            "output_name": "actions", "output_shape": [1, 52], "index_convention": "[start, stop)",
            "outputs": {"nominal_raw": [0, 26], "payload_raw": [26, 52]},
            "history": "Zero both histories on reset. Feed back raw actions after each policy step.",
        },
        "observation": observation,
        "gait_clock": {k: clock[k] for k in ("frequency", "linear_threshold", "angular_threshold")},
        "command_ranges": [ranges[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")],
        "preprocessing": {
            "order": "clip then scale, outside ONNX", "velocity_commands": ["vx_mps", "vy_mps", "yaw_radps"],
            "joint_pos": "q - default_joint_positions (rad)", "joint_vel": "dq - default_joint_velocities (rad/s)",
            "base_ang_vel": "body frame (rad/s)", "projected_gravity": "unit gravity in body frame",
            "gait_clock": "sin, cos of 2*pi*step*policy_dt*frequency. Mask at rest. Advance every inference.",
            "mass_ratio": "payload_link mass in kg, use zero at or below 1e-6 kg",
        },
        "control": {
            "policy_dt": dt * decimation, "physics_dt": dt, "decimation": decimation,
            "position_clip": action["clip"][".*"], "pd_and_torque_clipping": "external",
            "target_rad": (
                "clip(default_joint_positions + nominal_raw * action_scale, position_clip)"
                if actual_residual_type == "torque"
                else "clip(nominal_target + mass_ratio * residual_position_scale * tanh(payload_raw), position_clip)"
            ),
            "feedforward_nm": (
                "mass_ratio * residual_torque_scale * torque_limits * tanh(payload_raw)"
                if actual_residual_type == "torque" else "zero"
            ),
            "velocity_target_radps": 0.0,
            "limits_source": "simulation",
        },
        "payload": {
            "max_mass": mass,
            ("residual_torque_scale" if actual_residual_type == "torque" else "residual_position_scale"): factor,
        },
        "joint_names": names,
        "default_joint_positions": expand(robot["init_state"]["joint_pos"], names),
        "default_joint_velocities": expand(robot["init_state"]["joint_vel"], names),
        "action_scale": expand(action["scale"], names),
        "stiffness": [d["stiffness"] for d in drives],
        "damping": [d["damping"] for d in drives],
        "torque_limits": limits,
    }
