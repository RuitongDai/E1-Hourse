"""Log P2 policy outputs during collection without changing PPO updates."""

import torch
from rsl_rl.algorithms import PPO


def residual_metrics(actions: torch.Tensor, mean: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compare sampled and deterministic residuals before mass and torque scaling."""
    return {
        "Payload/action_saturation_rate": (actions.tanh().abs() > 0.95).float().mean(),
        "Payload/mean_saturation_rate": (mean.tanh().abs() > 0.95).float().mean(),
        "Payload/actor_mean": mean.mean(),
        "Payload/actor_abs_mean": mean.abs().mean(),
    }


class PayloadPPO(PPO):
    def process_env_step(self, obs, rewards, dones, extras):
        # PPO clears the transition after processing. Capture the matching pre-update
        # Gaussian mean and sample, without a second forward pass through the actor.
        metrics = residual_metrics(self.transition.actions, self.transition.distribution_params[0])
        # Isaac Lab reuses log dictionaries between resets. The logger retains each
        # step by reference and averages these scalars over the rollout.
        extras["log"] = {**extras.get("log", {}), **metrics}
        super().process_env_step(obs, rewards, dones, extras)
