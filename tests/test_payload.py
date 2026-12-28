"""P2 contract tests. Set E1_NEWTON_TEST=1 for a CPU MJWarp integration test."""

import hashlib
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab_tasks.utils import resolve_task_config

from e1_hourse.assets.e1_quadruped import E1_QUADRUPED_CFG, E1_QUADRUPED_JOINT_NAMES
from e1_hourse.tasks.locomotion import mdp

TASK = "RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload"


def config(*overrides):
    return resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp", *overrides])


@pytest.mark.parametrize("task", [TASK, TASK + "-Position"])
def test_shared_nominal_policy(task):
    from e1_hourse.assets.e1_quadruped_payload import NOMINAL_POLICY_PATH

    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"])
    action = cfg.actions.joint_pos
    assert Path(action.nominal_policy_path) == NOMINAL_POLICY_PATH
    assert action.nominal_policy_sha256 == hashlib.sha256(NOMINAL_POLICY_PATH.read_bytes()).hexdigest()


def test_payload_config():
    cfg, agent = config()
    cfg.validate()
    robot = cfg.scene.robot
    assert Path(robot.spawn.asset_path).name == "E1_Quadruped_payload.xml"
    assert cfg.sim.use_newton_actuators is False
    assert cfg.sim.dt == 0.005 and cfg.decimation == 4
    for key, actuator in robot.actuators.items():
        base = E1_QUADRUPED_CFG.actuators[key]
        assert isinstance(base, ImplicitActuatorCfg)
        assert isinstance(actuator, IdealPDActuatorCfg)
        assert actuator.stiffness == base.stiffness and actuator.damping == base.damping
        assert actuator.actuator_effort_limit == actuator.joint_effort_limit == base.joint_effort_limit
    action = cfg.actions.joint_pos
    assert action.class_type is mdp.PayloadResidualAction
    assert action.preserve_order and tuple(action.joint_names) == E1_QUADRUPED_JOINT_NAMES
    nominal = cfg.observations.policy.payload.params["nominal"]
    assert nominal.actions.func is mdp.last_nominal_action
    assert nominal.joint_pos.params["asset_cfg"].joint_names == action.joint_names
    assert nominal.joint_vel.params["asset_cfg"].joint_names == action.joint_names
    assert cfg.rewards.action_rate_l2 is None and cfg.rewards.base_height_l2.weight == -20
    event = cfg.events.randomize_rigid_body_mass_base
    assert event.mode == "reset" and event.params["operation"] == "abs"
    assert event.params["mass_distribution_params"] == (0.0, 20.0)
    assert event.params["asset_cfg"].body_names == ["payload_link"]
    other = cfg.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names[0]
    assert not re.fullmatch(other, "payload_link") and not re.fullmatch(other, "quadruped_base")
    assert agent.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    assert agent.actor.hidden_dims == [256, 128, 64] and agent.actor.distribution_cfg.init_std == 0.3
    assert tuple(agent.actor.distribution_cfg.std_range) == (0.05, 0.5)
    assert agent.algorithm.entropy_coef == 1e-4
    assert agent.save_interval == 500
    assert agent.critic.hidden_dims == [512, 256, 128]
    assert agent.experiment_name == "e1_quadruped_payload_flat"


def test_payload_exploration():
    from isaaclab.utils import to_dict
    from rsl_rl.modules import GaussianDistribution
    from rsl_rl.utils import resolve_callable

    from e1_hourse.tasks.locomotion.agents.payload_ppo import PayloadPPO, residual_metrics

    _, agent = config()
    assert resolve_callable(to_dict(agent)["algorithm"]["class_name"]) is PayloadPPO
    cfg = agent.actor.distribution_cfg
    dist = GaussianDistribution(3, init_std=cfg.init_std, std_range=cfg.std_range)
    with torch.no_grad():
        dist.std_param.copy_(torch.tensor([0.001, 0.3, 8.32]))
        dist.update(torch.zeros(1, 3))
        torch.testing.assert_close(dist.std, torch.tensor([[0.05, 0.3, 0.5]]))

    metrics = residual_metrics(torch.tensor([[-2., 0., 0., 0.]]), torch.tensor([[-2., 2., 0., 1.]]))
    assert metrics["Payload/action_saturation_rate"] == 0.25
    assert metrics["Payload/mean_saturation_rate"] == 0.5
    assert metrics["Payload/actor_mean"] == 0.25
    assert metrics["Payload/actor_abs_mean"] == 1.25


def test_frozen_export():
    cfg, _ = config()
    action = cfg.actions.joint_pos
    policy = mdp.FrozenNominalPolicy(action.nominal_policy_path, 8, "cpu")
    assert policy.sha256 == action.nominal_policy_sha256
    assert not policy.actor.training and all(not p.requires_grad for p in policy.actor.parameters())
    obs = torch.randn(8, 89, generator=torch.Generator().manual_seed(7), requires_grad=True)
    policy.compute(obs)
    assert not policy.current.requires_grad and policy.current.shape == (8, 26)
    assert not policy.previous.any()
    policy.advance()
    policy.reset(torch.tensor([1, 5]))
    assert not policy.previous[[1, 5]].any()
    torch.testing.assert_close(policy.previous[0], policy.actor(obs[:1])[0], rtol=1e-4, atol=2e-5)


def test_frozen_onnx_matches_when_available():
    import onnx
    from onnx.reference import ReferenceEvaluator

    from e1_hourse.assets.e1_quadruped_payload import NOMINAL_POLICY_PATH

    path = NOMINAL_POLICY_PATH.with_suffix(".onnx")
    if not path.is_file():
        pytest.skip("P2 only requires the TorchScript export")
    policy = mdp.FrozenNominalPolicy(NOMINAL_POLICY_PATH, 1, "cpu")
    model = onnx.load(path)
    graph = model.graph
    assert len(graph.initializer) == 8
    for param in graph.initializer:
        assert torch.equal(policy.actor.state_dict()[param.name], torch.tensor(onnx.numpy_helper.to_array(param)))
    obs = torch.randn(1, 89, generator=torch.Generator().manual_seed(7))
    policy.compute(obs)
    reference = ReferenceEvaluator(model).run(None, {graph.input[0].name: obs.numpy()})[0]
    torch.testing.assert_close(policy.current, torch.from_numpy(reference), rtol=1e-4, atol=2e-5)


def test_curriculum_windows():
    cfg, _ = config()
    event = cfg.events.randomize_rigid_body_mass_base
    curriculum = cfg.curriculum.payload_levels
    params = curriculum.params
    params.update(min_episodes=1, check_interval=1, required_passes=2)
    rewards = SimpleNamespace(
        get_term_cfg=lambda name: SimpleNamespace(weight=1.0),
        _episode_sums={key: torch.ones(4) for key in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp")},
    )
    mass = torch.tensor([[1.], [5.], [15.], [25.]])
    robot = SimpleNamespace(body_names=["payload_link"], data=SimpleNamespace(body_mass=SimpleNamespace(torch=mass)))
    env = SimpleNamespace(
        device="cpu", scene={"robot": robot}, num_envs=4, max_episode_length=50, step_dt=0.02,
        episode_length_buf=torch.zeros(4), reward_manager=rewards, common_step_counter=0,
        termination_manager=SimpleNamespace(terminated=torch.zeros(4, dtype=torch.bool)),
        event_manager=SimpleNamespace(get_term_cfg=lambda name: event),
    )
    term = mdp.PayloadCurriculum(curriculum, env)
    assert term(env, slice(None), **params) == 20.0
    assert not term.episode_counts.any()
    env.episode_length_buf[:] = 50
    for step, failed in enumerate((False, True, False, False), start=1):
        env.common_step_counter = step
        env.termination_manager.terminated[2] = failed
        assert term(env, slice(0, 3), **params) == (30.0 if step == 4 else 20.0)
    assert event.params["mass_distribution_params"] == (0.0, 30.0)
    env.common_step_counter += 1
    term(env, slice(0, 3), **params)
    assert term.pass_count == 0  # no samples yet in the new bin
    event.params["mass_distribution_params"] = (40., 40.)
    fixed = mdp.PayloadCurriculum(curriculum, env)
    assert fixed(env, slice(None), **params) == 40.0


@pytest.mark.skipif(os.getenv("E1_NEWTON_TEST") != "1", reason="Requires Newton and MJCF importer")
def test_newton_payload_rollout():
    import gymnasium as gym

    cfg, _ = config("env.events.randomize_rigid_body_mass_base.params.mass_distribution_params=[20.0,20.0]")
    from scripts.evaluation.recorder import LocalPlane

    cfg.scene.terrain.class_type = LocalPlane
    cfg.scene.sky_light = cfg.scene.terrain.visual_material = None
    cfg.sim.device = "cpu"
    cfg.sim.physics.use_cuda_graph = False
    cfg.sim.visualizers = []
    cfg.scene.num_envs = 3
    cfg.seed = 7
    cfg.events.randomize_actuator_gains = None
    with gym.make(TASK, cfg=cfg) as wrapped, torch.inference_mode():
        env = wrapped.unwrapped
        obs, _ = env.reset()
        term = env.action_manager.get_term("joint_pos")
        robot = env.scene["robot"]
        assert obs["policy"].shape == (3, 142) and obs["critic"].shape == (3, 150)
        assert not robot.data.joint_stiffness.torch.any()
        torch.testing.assert_close(term.mass_ratio, torch.full((3, 1), 0.25))
        assert not obs["policy"][:, 61:87].any() and not obs["policy"][:, 115:141].any()
        torch.testing.assert_close(env.observation_manager.compute()["policy"], obs["policy"])
        torch.testing.assert_close(obs["policy"][:, 87:89], obs["critic"][:, 90:92])
        torch.testing.assert_close(obs["policy"][:, 87:89], mdp.gait_clock(env, "base_velocity"))
        base = term.nominal.actor(obs["policy"][:, :89])
        torch.testing.assert_close(obs["policy"][:, 89:115], base)
        actions = torch.ones(3, 26)
        obs, reward, _, _, _ = env.step(actions)
        assert torch.isfinite(reward).all()
        torch.testing.assert_close(obs["policy"][:, 61:87], base.clamp(-100, 100))
        torch.testing.assert_close(obs["policy"][:, 115:141], actions)
        torch.testing.assert_close(term.residual_torque, 0.125 * term.torque_limits * actions.tanh())
        torch.testing.assert_close(term.applied_torque, term.requested_torque.clamp(-term.torque_limits, term.torque_limits))
        assert mdp.residual_torque_rate_l2(env).min() > 0
        # Force a partial reset and change only the just-reset environment's mass.
        event = env.event_manager.get_term_cfg("randomize_rigid_body_mass_base")
        event.params["mass_distribution_params"] = (0.0, 0.0)
        env.episode_length_buf[1] = env.max_episode_length - 1
        obs, _, _, timeout, _ = env.step(actions)
        assert timeout.tolist() == [False, True, False]
        assert not obs["policy"][1, 61:87].any() and not obs["policy"][1, 115:].any()
        assert obs["policy"][0, -1] == 0.25
        assert not mdp.residual_torque_rate_l2(env).any()
        env.step(actions)
        assert not term.residual_torque[1].any() and term.residual_torque[0].abs().min() > 0

        # Inspect the explicit drive before stepping physics. At zero velocity the
        # ankle PD requests 36 N m, so even a small positive residual must clip.
        ankle = E1_QUADRUPED_JOINT_NAMES.index("front_right_ankle_pitch_joint")
        robot.data.joint_vel.torch.zero_()
        term.processed_actions.copy_(robot.data.joint_pos.torch[:, term._joint_ids])
        term.processed_actions[:, ankle] += 36.0 / 80.0
        term.apply_actions()
        env.scene.write_data_to_sim()
        torch.testing.assert_close(
            term.requested_torque[:, ankle], 36.0 + term.residual_torque[:, ankle], atol=1e-4, rtol=0
        )
        torch.testing.assert_close(term.applied_torque[:, ankle], torch.full((3,), 36.0))
