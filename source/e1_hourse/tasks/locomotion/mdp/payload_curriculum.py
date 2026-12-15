"""Grow the absolute payload range after consecutive successful windows."""

import torch
from isaaclab.managers import ManagerTermBase


class PayloadCurriculum(ManagerTermBase):
    """Count completed episodes by mass before the reset event samples a new payload."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.event = env.event_manager.get_term_cfg("randomize_rigid_body_mass_base")
        if self.event.params["operation"] != "abs":
            raise ValueError("Payload curriculum expects absolute mass in kg")
        self.min_payload, self.max_payload = self.event.params["mass_distribution_params"]
        target = cfg.params["target_max_payload"]
        increment = cfg.params["payload_increment"]
        if not 0 <= self.min_payload <= self.max_payload <= target or increment <= 0:
            raise ValueError("Invalid payload range or increment")
        self.fixed = self.min_payload == self.max_payload
        # Keep a separate light-load bin and avoid unreachable bins for custom ranges.
        edges = [2.0]
        edge = increment
        while edge < target:
            edges.append(edge)
            edge += increment
        self.edges = sorted({x for x in edges if self.min_payload < x < target})
        self.boundaries = torch.tensor(self.edges, device=env.device)
        self.episode_counts = torch.zeros(len(self.edges) + 1, device=env.device)
        self.success_counts = torch.zeros_like(self.episode_counts)
        self.payload_id = env.scene["robot"].body_names.index("payload_link")
        self.pass_count = 0
        self.last_check_step = 0

    def __call__(
        self, env, env_ids, target_max_payload: float, payload_increment: float,
        tracking_threshold: float, success_threshold: float, min_episodes: int,
        check_interval: int, required_passes: int,
    ) -> float:
        if self.fixed or self.max_payload >= target_max_payload:
            return self.max_payload
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        else:
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        steps = env.episode_length_buf[env_ids]
        duration = steps.clamp_min(1) * env.step_dt
        success = (steps >= 0.95 * env.max_episode_length) & ~env.termination_manager.terminated[env_ids]
        rewards = env.reward_manager
        for name in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp"):
            weight = rewards.get_term_cfg(name).weight
            score = rewards._episode_sums[name][env_ids] / (weight * duration)
            success &= score >= tracking_threshold

        mass = env.scene["robot"].data.body_mass.torch[env_ids, self.payload_id]
        bins = torch.bucketize(mass.contiguous(), self.boundaries)
        self.episode_counts.scatter_add_(0, bins, (steps > 0).float())
        self.success_counts.scatter_add_(0, bins, success.float())
        if env.common_step_counter - self.last_check_step < check_interval:
            return self.max_payload
        self.last_check_step = env.common_step_counter
        active = 1 + sum(edge < self.max_payload for edge in self.edges)
        counts = self.episode_counts[:active]
        if not torch.all(counts >= min_episodes).item():
            return self.max_payload

        rates = self.success_counts[:active] / counts
        self.pass_count = self.pass_count + 1 if torch.all(rates >= success_threshold).item() else 0
        print(f"[Payload] max={self.max_payload:g} kg, success={rates.tolist()}, passes={self.pass_count}")
        if self.pass_count >= required_passes:
            self.max_payload = min(self.max_payload + payload_increment, target_max_payload)
            self.event.params["mass_distribution_params"] = (self.min_payload, self.max_payload)
            self.pass_count = 0
        self.episode_counts.zero_()
        self.success_counts.zero_()
        return self.max_payload
