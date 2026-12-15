"""Build nominal and residual observations from the same noisy sensor sample."""

import torch

from isaaclab.managers import ManagerTermBase, ObservationManager


def last_nominal_action(env):
    return env.action_manager.get_term("joint_pos").nominal.previous


class PayloadObservation(ManagerTermBase):
    """Run P1 once per decision, including when rollout code asks for observations twice."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        group = cfg.params["nominal"]
        group.enable_corruption = env.cfg.observations.policy.enable_corruption
        self.manager = ObservationManager({"nominal": group}, env)

    def __call__(self, env, nominal):
        term = env.action_manager.get_term("joint_pos")
        policy = term.nominal
        if policy.observation is None:
            policy.compute(self.manager.compute_group("nominal"))
        return torch.cat((policy.observation, policy.current, term.raw_actions, term.mass_ratio), dim=-1)

    def reset(self, env_ids=None):
        self.manager.reset(env_ids)


def payload_privileged(env, sensor_cfg):
    """Augment clean critic inputs with mass, previous base action, height, contacts and torques."""
    term = env.action_manager.get_term("joint_pos")
    sensor = env.scene.sensors[sensor_cfg.name]
    contacts = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    height = env.scene["robot"].data.root_link_pos_w.torch[:, 2:3]
    return torch.cat(
        (term.mass_ratio, term.nominal.previous, height, contacts.float(), term.applied_torque / term.torque_limits),
        dim=-1,
    )
