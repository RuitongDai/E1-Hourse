"""Evaluation-only Isaac Lab callbacks. All reductions stay on the simulation device."""

from pathlib import Path

import torch
from isaaclab.managers import RecorderTerm
from isaaclab.sim import GroundPlaneCfg
from isaaclab.terrains import TerrainImporter
from isaaclab.utils.math import euler_xyz_from_quat

from e1_hourse.tasks.locomotion.mdp.payload_actions import PayloadResidualAction

FEET = [f"{side}_ankle_roll_link" for side in ("front_right", "front_left", "rear_right", "rear_left")]


class LocalPlane(TerrainImporter):
    """Optional offline collision plane, with the task's configured material."""

    def import_ground_plane(self, name, size=None):
        path = f"{self.cfg.prim_path}/{name}"
        self.terrain_prim_paths.append(path)
        cfg = GroundPlaneCfg(usd_path=str(Path(__file__).with_name("plane.usda").resolve()),
                             physics_material=self.cfg.physics_material)
        cfg.func(path, cfg)


class MeasuredAction(PayloadResidualAction):
    def apply_actions(self):
        # Capture exactly the state seen by the explicit PD, before the solver advances.
        self.q = self._asset.data.joint_pos.torch[:, self._joint_ids].clone()
        self.dq = self._asset.data.joint_vel.torch[:, self._joint_ids].clone()
        super().apply_actions()


class EvaluationRecorder(RecorderTerm):
    """Measure only the first episode per world, including the terminal step."""

    def begin(self, num_traces):
        env = self._env
        self.term = env.action_manager.get_term("joint_pos")
        self.sensor = env.scene.sensors["contact_forces"]
        self.contact_ids = [self.sensor.body_names.index(name) for name in FEET]
        self.data = env.scene["robot"].data
        self.feet = [env.scene["robot"].body_names.index(name) for name in FEET]
        self.steps = self.ticks = 0
        self.lengths = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.failed = torch.zeros_like(self.lengths, dtype=torch.bool)
        self.active = torch.ones_like(self.failed)
        self.prev_vz = self.data.root_lin_vel_w.torch[:, 2].clone()
        self.count = num_traces
        self.traces = {}
        self.sums = {}
        self.peak = torch.zeros_like(self.term.torque_limits)

    def add(self, key, value):
        if key not in self.sums:
            self.sums[key] = torch.zeros_like(value)
        mask = self.active if value.ndim == 1 else self.active[:, None]
        self.sums[key].add_(torch.where(mask, value, 0.0))

    def trace(self, tick, capacity, **values):
        if not self.count:
            return
        for name, value in values.items():
            if name not in self.traces:
                self.traces[name] = value.new_empty((capacity, self.count, *value.shape[1:]))
            self.traces[name][tick].copy_(value[:self.count])

    def record_post_physics_decimation_step(self):
        t = self.term
        requested, applied = t.requested_torque, t.applied_torque
        residual = t.residual_torque
        pd = requested - residual
        utilization = applied.abs() / t.torque_limits
        self.add("pd_abs_nm", pd.abs())
        self.add("residual_abs_nm", residual.abs())
        self.add("applied_abs_nm", applied.abs())
        self.add("requested_abs_nm", requested.abs())
        self.add("utilization", utilization)
        self.add("over_limit_rate", (requested.abs() > t.torque_limits).float())
        self.add("power_abs_w", (applied * t.dq).abs())
        self.add("joint_error_sq", (t.processed_actions - t.q).square())
        self.peak = torch.maximum(self.peak, torch.where(self.active[:, None], utilization, 0.0))
        self.trace(self.ticks, self._env.max_episode_length * self._env.cfg.decimation,
                   q=t.q, dq=t.dq, target=t.processed_actions, pd=pd, residual=residual,
                   requested=requested, applied=applied)
        self.ticks += 1
        return None, None

    def record_post_step(self):
        # Called after scene.update and termination checks, before same-step autoreset.
        env, data = self._env, self.data
        pos = data.root_link_pos_w.torch
        vel = data.root_lin_vel_b.torch
        omega = data.root_ang_vel_b.torch
        vz = data.root_lin_vel_w.torch[:, 2]
        roll, pitch, yaw = euler_xyz_from_quat(data.root_link_quat_w.torch)
        cmd = env.command_manager.get_command("base_velocity")
        contact = self.sensor.data.current_contact_time.torch[:, self.contact_ids] > 0
        feet = data.body_link_pos_w.torch[:, self.feet]
        slip = data.body_link_lin_vel_w.torch[:, self.feet, :2].norm(dim=2)
        height = pos[:, 2]
        self.add("vx_mps", vel[:, 0])
        self.add("vy_mps", vel[:, 1])
        self.add("yaw_radps", omega[:, 2])
        self.add("velocity_sq", (vel[:, :2] - cmd[:, :2]).square().sum(1))
        self.add("yaw_sq", (omega[:, 2] - cmd[:, 2]).square())
        self.add("height_m", height)
        self.add("height_error_sq", (height - 0.658).square())
        self.add("pitch_sq", pitch.rad2deg().square())
        self.add("roll_sq", roll.rad2deg().square())
        self.add("roll_rate_sq", omega[:, 0].square())
        self.add("pitch_rate_sq", omega[:, 1].square())
        self.add("vertical_acc_sq", ((vz - self.prev_vz) / env.step_dt).square())
        self.prev_vz.copy_(vz)
        self.add("contacts", contact.float().sum(1))
        self.add("slip", (slip * contact).sum(1))
        self.trace(self.steps, env.max_episode_length, base_pos_w=pos, velocity_b=vel, omega_b=omega,
                   rpy_rad=torch.stack((roll, pitch, yaw), 1), foot_contact=contact, foot_pos_w=feet)
        self.lengths += self.active
        self.failed |= self.active & (env.reset_terminated | env.termination_manager.get_term("terrain_out_of_bounds"))
        self.active &= ~env.reset_buf
        self.steps += 1
        return None, None
