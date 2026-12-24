"""Evaluate paired P1-only / P1 + P2 first episodes in headless Newton MJWarp."""

import argparse
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch
import yaml

if __package__:
    from .metrics import read_csv, reduce_batch, summarize, write_csv
else:
    from metrics import read_csv, reduce_batch, summarize, write_csv

TASK = "RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload"
MOTIONS = [(vx, 0., 0.) for vx in (0., 0.3, 0.4, 0.8, -0.4)] + [
    (0., 0.3, 0.), (0., -0.3, 0.), (0., 0., 0.5), (0., 0., -0.5)
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="P2 model_N.pt training checkpoint")
    p.add_argument("--output", type=Path, help="New or empty directory for this run")
    p.add_argument("--resume", action="store_true", help="Reuse completed pairs from an interrupted run")
    p.add_argument("--plot", action="store_true", help="Also generate figures after the simulation closes")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--local-plane", action="store_true", help="Use the bundled offline collision plane")
    p.add_argument("--payloads", type=float, nargs="+", default=[float(x) for x in range(0, 81, 10)],
                   help="Fixed loads in kg")
    p.add_argument("--modes", choices=["nominal", "residual"], nargs="+", default=["nominal", "residual"])
    p.add_argument("--num_envs", type=int, default=128, help="Worlds per seed, load, command and mode")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="Paired initial states")
    p.add_argument("--duration", type=float, default=20., help="Episode length in seconds, multiple of 0.02")
    p.add_argument("--vx", type=float, default=0.4)
    p.add_argument("--vy", type=float, default=0.)
    p.add_argument("--yaw", type=float, default=0., help="Yaw rate in rad/s")
    p.add_argument("--suite", action="store_true", help="Use all nine motion commands instead of vx/vy/yaw")
    p.add_argument("--velocity-tol", type=float, default=0.1, help="Planar velocity RMSE threshold in m/s")
    p.add_argument("--yaw-tol", type=float, default=0.15, help="Yaw rate RMSE threshold in rad/s")
    p.add_argument("--traces", type=int, default=1, help="Number of example worlds per batch to save as NPZ")
    a = p.parse_args(argv)
    if any(len(set(xs)) != len(xs) for xs in (a.payloads, a.modes, a.seeds)):
        p.error("Duplicate seeds, payloads or modes would double-count trials")
    if not all(0 <= kg <= 80 for kg in a.payloads) or min(a.seeds) < 0:
        p.error("Use payloads in [0,80] kg and non-negative seeds")
    if a.num_envs < 1 or not 0 <= a.traces <= a.num_envs:
        p.error("Require num_envs > 0 and 0 <= traces <= num_envs")
    if not all(math.isfinite(x) and x > 0 for x in (a.duration, a.velocity_tol, a.yaw_tol)):
        p.error("Positive, finite duration and thresholds required")
    if a.duration < 0.02 or not math.isclose(a.duration * 50, round(a.duration * 50)):
        p.error("Duration must be a multiple of 0.02 s")
    if not (-0.6 <= a.vx <= 1 and abs(a.vy) <= 0.5 and abs(a.yaw) <= 0.5) or 0 < math.hypot(a.vx, a.vy) <= 0.2:
        p.error("Use vx in [-0.6,1], vy and yaw in [-0.5,0.5]. The task zeros planar speeds in (0,0.2] m/s")
    a.commands = MOTIONS if a.suite else [(a.vx, a.vy, a.yaw)]
    a.checkpoint = a.checkpoint.resolve()
    a.output = a.output or Path("outputs/evaluation") / a.checkpoint.parent.name / a.checkpoint.stem
    if a.resume and not (a.output / "config.yaml").is_file():
        p.error("--resume requires an existing run with config.yaml")
    if not a.resume and a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())):
        p.error(f"{a.output} is not empty. Select another --output to preserve existing results")
    return a


def load_actor(checkpoint, cfg, device):
    """Recreate the deterministic ELU MLP, excluding the Gaussian exploration parameter."""
    from rsl_rl.modules import MLP

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["actor_state_dict"]
    if state["mlp.0.weight"].shape[1] != 142:
        raise ValueError("Expected a 142-input Walk residual checkpoint. Train stage 2 with the new gait clock.")
    actor = MLP(142, 26, cfg.hidden_dims, activation=cfg.activation)
    weights = {k.removeprefix("mlp."): v for k, v in state.items() if k != "distribution.std_param"}
    actor.load_state_dict(weights, strict=True)
    if cfg.obs_normalization or not all(torch.isfinite(w).all() for w in actor.parameters()):
        raise ValueError("Expected a finite P2 MLP without observation normalization")
    return actor.eval().to(device)


def setup(a):
    from isaaclab.managers import DatasetExportMode, RecorderManagerBaseCfg, RecorderTermCfg
    from isaaclab_tasks.utils import resolve_task_config
    import e1_hourse.tasks.locomotion  # noqa: F401 - register Gym tasks

    if __package__:
        from . import recorder
    else:
        import recorder

    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"])
    # A different frozen gait can have the same width but invalidate the paired comparison.
    snapshot = a.checkpoint.parent / "params" / "env.yaml"
    if snapshot.is_file():
        saved = yaml.load(snapshot.read_text(), Loader=yaml.BaseLoader)
        if saved["actions"]["joint_pos"]["nominal_policy_sha256"] != cfg.actions.joint_pos.nominal_policy_sha256:
            raise ValueError("P2 checkpoint was trained with a different P1 SHA-256")
        clock = saved["observations"]["policy"]["payload"]["params"]["nominal"]["gait_clock"]["params"]
        current = cfg.observations.policy.payload.params["nominal"].gait_clock.params
        if clock != {name: str(value) for name, value in current.items()}:
            raise ValueError("P2 training and evaluation gait clocks differ")
    cfg.seed = a.seeds[0]
    cfg.scene.num_envs = a.num_envs
    cfg.sim.device = a.device
    cfg.sim.physics.use_cuda_graph = False
    cfg.sim.visualizers = []
    # Isaac Lab uses ceil(duration / step_dt). Avoid a spurious extra tick for e.g. 0.14 s.
    cfg.episode_length_s = math.nextafter(a.duration, 0.)
    cfg.scene.sky_light = None
    cfg.scene.terrain.visual_material = None
    if a.local_plane:
        cfg.scene.terrain.class_type = recorder.LocalPlane
    cfg.observations.policy.enable_corruption = False
    cfg.events.randomize_push_robot = None
    cfg.events.randomize_actuator_gains = None
    cfg.events.randomize_rigid_body_mass_others = None
    cfg.events.randomize_rigid_body_material = None
    cfg.curriculum.payload_levels = None
    cmd = cfg.commands.base_velocity
    cmd.heading_command = cmd.debug_vis = False
    cmd.rel_standing_envs = 0.
    cmd.resampling_time_range = (a.duration + 1., a.duration + 1.)
    cfg.actions.joint_pos.class_type = recorder.MeasuredAction
    cfg.recorders = RecorderManagerBaseCfg(dataset_export_mode=DatasetExportMode.EXPORT_NONE,
                                           export_in_record_pre_reset=False)
    cfg.recorders.evaluation = RecorderTermCfg(class_type=recorder.EvaluationRecorder)
    cfg.validate()
    return cfg, load_actor(a.checkpoint, agent.actor, a.device), recorder.FEET


def run_batch(env, actor, rec, a, case, reference):
    mode, kg = case["mode"], case["payload_kg"]
    term = env.action_manager.get_term("joint_pos")
    term.cfg.residual_torque_scale = 0. if mode == "nominal" else 0.5
    event = env.event_manager.get_term_cfg("randomize_rigid_body_mass_base")
    event.params["mass_distribution_params"] = (kg, kg)
    ranges = env.command_manager.get_term("base_velocity").cfg.ranges
    vx, vy, yaw = case["vx"], case["vy"], case["yaw"]
    ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = (vx, vx), (vy, vy), (yaw, yaw)
    obs, _ = env.reset(seed=case["seed"])
    rec.begin(a.traces)
    data = rec.data
    initial = torch.cat((obs["policy"], data.root_link_pos_w.torch, data.root_link_quat_w.torch,
                         data.root_lin_vel_b.torch), dim=1)
    if reference is not None:
        torch.testing.assert_close(initial, reference, rtol=0, atol=1e-5)
    expected = initial.new_tensor([vx, vy, yaw]).expand(env.num_envs, 3)
    torch.testing.assert_close(env.command_manager.get_command("base_velocity"), expected)
    mass = data.body_mass.torch[:, term.payload_id]
    torch.testing.assert_close(mass, torch.full_like(mass, kg), rtol=0, atol=2e-6)
    for step in range(env.max_episode_length):
        actions = actor(obs["policy"]) if mode == "residual" else torch.zeros_like(term.raw_actions)
        obs, _, _, _, _ = env.step(actions)
        if (step + 1) % 10 == 0 and not rec.active.any():
            break
    if rec.ticks != rec.steps * env.cfg.decimation or rec.active.any():
        raise RuntimeError("Incomplete recorder samples or unexpected time limit")
    return initial


def trace_file(root, case, index):
    name = "cmd{vx}_{vy}_{yaw}_kg{payload_kg}_{mode}_seed{seed}".format(**case)
    return root / "trajectories" / f"{name}_env{index}.npz"


def save_batch(env, rec, a, case, feet):
    from e1_hourse.assets.e1_quadruped import E1_QUADRUPED_JOINT_NAMES

    decimation = env.cfg.decimation
    lengths = rec.lengths.cpu().numpy()
    body, joints = reduce_batch({k: v.cpu().numpy() for k, v in rec.sums.items()}, rec.peak.cpu().numpy(),
                                lengths, rec.failed.cpu().numpy(), env.max_episode_length, env.step_dt,
                                decimation, a.velocity_tol, a.yaw_tol)
    episodes = [dict(case, env_id=i, **{k: v[i] for k, v in body.items()}) for i in range(env.num_envs)]
    limits = rec.term.torque_limits[0].cpu().numpy()
    joint_rows = []
    for j, name in enumerate(E1_QUADRUPED_JOINT_NAMES):
        values = {k: x[:, j].mean() for k, x in joints.items()}
        values["peak_utilization"] = joints["peak_utilization"][:, j].max()
        joint_rows.append(dict(case, joint=name, limit_nm=limits[j], **values))
    if (case["mode"] == "nominal" or case["payload_kg"] == 0) and joints["residual_abs_nm"].any():
        raise RuntimeError("Unexpected non-zero compensation in the baseline")
    for i in range(rec.count):
        n = lengths[i]
        arrays = {name: x[:n if len(x) == env.max_episode_length else n * decimation, i].cpu().numpy()
                  for name, x in rec.traces.items()}
        dest = trace_file(a.output, case, i)
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **case, env_id=i, joint_names=E1_QUADRUPED_JOINT_NAMES,
                                foot_names=feet, limits=limits, control_s=np.arange(1, n + 1) * env.step_dt,
                                physics_s=np.arange(n * decimation) * env.physics_dt, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(dest)
    return episodes, joint_rows


def evaluate_pair(env, actor, rec, a, conditions, feet):
    """Checkpoint only full sets of modes so initial states can always be compared."""
    key = "cmd{vx}_{vy}_{yaw}_kg{payload_kg}_seed{seed}".format(**conditions)
    folder = a.output / ".batches"
    body_file = folder / f"{key}_episodes.csv"
    joint_file = folder / f"{key}_joints.csv"
    cases = [dict(conditions, mode=mode) for mode in a.modes]
    if a.resume and body_file.is_file() and joint_file.is_file() and all(
        trace_file(a.output, case, i).is_file() for case in cases for i in range(a.traces)
    ):
        body, joints = read_csv(body_file), read_csv(joint_file)
        if len(body) == a.num_envs * len(cases) and len(joints) == 26 * len(cases):
            print(f"Reusing {key}", flush=True)
            return body, joints
    reference = None
    body, joints = [], []
    for case in cases:
        reference = run_batch(env, actor, rec, a, case, reference)
        batch, per_joint = save_batch(env, rec, a, case, feet)
        body.extend(batch)
        joints.extend(per_joint)
        row = summarize(batch)[0]
        print(f"{case}  survived={row['survival_rate']:.1%}  success={row['success_rate']:.1%}", flush=True)
    write_csv(joint_file, joints)
    write_csv(body_file, body)
    return body, joints


@torch.inference_mode()
def main():
    import gymnasium as gym

    a = parse_args()
    cfg, actor, feet = setup(a)
    with gym.make(TASK, cfg=cfg) as wrapped:
        env = wrapped.unwrapped
        if env._physics_handles_decimation or env.max_episode_length != round(a.duration / env.step_dt):
            raise RuntimeError("Expected explicit per-substep PD and an exact integer episode horizon")
        rec = env.recorder_manager._terms["evaluation"]
        meta = dict(vars(a), checkpoint=str(a.checkpoint), output=str(a.output), task=TASK,
                    checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                    nominal_sha256=cfg.actions.joint_pos.nominal_policy_sha256, step_dt=env.step_dt,
                    physics_dt=env.physics_dt, target_height_m=0.658, residual_torque_scale=0.5,
                    pose_range=cfg.events.randomize_reset_base.params["pose_range"])
        for option in ("resume", "plot"):
            meta.pop(option)
        config_path = a.output / "config.yaml"
        config = yaml.safe_dump(meta, sort_keys=False)
        if a.resume:
            if yaml.safe_load(config_path.read_text()) != yaml.safe_load(config):
                raise ValueError("Configuration or model mismatch. Use the original arguments or a new --output")
        else:
            a.output.mkdir(parents=True, exist_ok=True)
            with config_path.open("x") as stream:
                stream.write(config)
        (a.output / "trajectories").mkdir(exist_ok=True)
        (a.output / ".batches").mkdir(exist_ok=True)
        episodes, joints = [], []
        for vx, vy, yaw in a.commands:
            for kg in a.payloads:
                for seed in a.seeds:
                    conditions = dict(vx=vx, vy=vy, yaw=yaw, payload_kg=kg, seed=seed)
                    batch, per_joint = evaluate_pair(env, actor, rec, a, conditions, feet)
                    episodes.extend(batch)
                    joints.extend(per_joint)
        write_csv(a.output / "episodes.csv", episodes)
        write_csv(a.output / "joint_metrics.csv", joints)
        write_csv(a.output / "summary.csv", summarize(episodes))
        print(f"Results saved to {a.output.resolve()}")
    if a.plot:
        if __package__:
            from .plot_results import plot
        else:
            from plot_results import plot
        plot(a.output)


if __name__ == "__main__":
    main()
