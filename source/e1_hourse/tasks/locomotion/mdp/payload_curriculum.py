import torch

from isaaclab.managers import ManagerTermBase


class PayloadCurriculum(ManagerTermBase):

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.max_payload = cfg.params["initial_max_payload"]
        self.pass_count = 0
        self.last_check_step = 0
        # 负载统计区间：
        # 0.1~2, 2~10, 10~20, ..., 70~80
        target = cfg.params["target_max_payload"]
        self.boundaries = torch.cat([
            torch.tensor([2.0], device=env.device),
            torch.arange(10.0, target, 10.0, device=env.device),
        ])
        num_bins = len(self.boundaries) + 1
        self.episode_counts = torch.zeros(
            num_bins, device=env.device
        )
        self.success_counts = torch.zeros(
            num_bins, device=env.device
        )
        self.payload_id = env.scene["robot"].body_names.index(
            "payload_link"
        )
    def __call__(
        self,
        env,
        env_ids,
        nominal_mass: float = 60.0,
        min_payload: float = 0.1,
        initial_max_payload: float = 10.0,
        target_max_payload: float = 80.0,
        payload_increment: float = 10.0,
        tracking_threshold: float = 0.8,
        success_threshold: float = 0.9,
        min_episodes: int = 64,
        check_interval: int = 5000,
        required_passes: int = 2,
    ) -> float:
        # 1. 排除环境初始化时尚未运行的 Episode
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        else:
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        env_ids = env_ids[
            env.episode_length_buf[env_ids] > 0
        ]
        if len(env_ids) == 0:
            return self.max_payload
        # 2. 获取刚结束的 Episode 的实际负载
        robot = env.scene["robot"]
        payload_mass = robot.data.body_mass.torch[
            env_ids, self.payload_id
        ]
        # 3. 计算 Episode 速度跟踪表现
        episode_steps = env.episode_length_buf[env_ids]
        episode_time = episode_steps * env.step_dt
        reward_manager = env.reward_manager
        lin_weight = reward_manager.get_term_cfg(
            "track_lin_vel_xy_exp"
        ).weight
        yaw_weight = reward_manager.get_term_cfg(
            "track_ang_vel_z_exp"
        ).weight
        lin_score = reward_manager._episode_sums[
            "track_lin_vel_xy_exp"
        ][env_ids] / (lin_weight * episode_time)
        yaw_score = reward_manager._episode_sums[
            "track_ang_vel_z_exp"
        ][env_ids] / (yaw_weight * episode_time)
        # 4. 判断当前 Episode 是否成功
        success = (
            (lin_score >= tracking_threshold)
            & (yaw_score >= tracking_threshold)
            & (
                episode_steps
                >= 0.95 * env.max_episode_length
            )
            & (~env.termination_manager.terminated[env_ids])
        )
        # 5. 根据负载重量划分统计区间
        bin_ids = torch.bucketize(
            payload_mass,
            self.boundaries,
        )
        self.episode_counts.scatter_add_(
            0,
            bin_ids,
            torch.ones_like(payload_mass),
        )
        self.success_counts.scatter_add_(
            0,
            bin_ids,
            success.float(),
        )
        # 6. 定期检查是否达到课程升级条件
        step = env.common_step_counter
        if step - self.last_check_step < check_interval:
            return self.max_payload

        self.last_check_step = step
        num_active_bins = int(self.max_payload / 10) + 1
        counts = self.episode_counts[:num_active_bins]
        successes = self.success_counts[:num_active_bins]
        # 每个负载区间都必须有足够的 Episode
        if not torch.all(counts >= min_episodes).item():
            return self.max_payload
        success_rates = successes / counts
        # 7. 判断是否满足升级要求
        if torch.all(
            success_rates >= success_threshold
        ).item():
            self.pass_count += 1
        else:
            self.pass_count = 0
        print(
            f"[Payload Curriculum] "
            f"max_payload={self.max_payload:.1f} kg, "
            f"success_rates={success_rates.tolist()}, "
            f"pass_count={self.pass_count}"
        )
        # 8. 扩大负载随机化范围
        if (
            self.pass_count >= required_passes
            and self.max_payload < target_max_payload
        ):
            self.max_payload = min(
                self.max_payload + payload_increment,
                target_max_payload,
            )
            event_cfg = env.event_manager.get_term_cfg(
                "randomize_rigid_body_mass_base"
            )
            event_cfg.params["mass_distribution_params"] = (
                min_payload / nominal_mass,
                self.max_payload / nominal_mass,
            )
            env.event_manager.set_term_cfg(
                "randomize_rigid_body_mass_base",
                event_cfg,
            )
            self.pass_count = 0
            print(
                f"[Payload Curriculum] Upgrade: "
                f"{min_payload:.1f}~"
                f"{self.max_payload:.1f} kg"
            )
        # 9. 清空当前统计窗口
        self.episode_counts.zero_()
        self.success_counts.zero_()
        return self.max_payload
