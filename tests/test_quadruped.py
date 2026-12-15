from pathlib import Path
from xml.etree import ElementTree

import pytest


@pytest.mark.parametrize("terrain", ["Flat", "Rough"])
def test_quadruped(terrain):
    from isaaclab_tasks.utils import resolve_task_config

    from e1_hourse.tasks.locomotion import mdp

    task = f"RobotLab-Isaac-Velocity-{terrain}-E1-Quadruped"
    env, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    env.validate()
    assert agent.experiment_name == f"e1_quadruped_{terrain.lower()}"
    assert agent.algorithm.class_name == "PPO"
    assert agent.max_iterations == (10000 if terrain == "Flat" else 20000)
    assert env.scene.terrain.terrain_type == ("plane" if terrain == "Flat" else "generator")
    assert (env.curriculum.terrain_levels is None) == (terrain == "Flat")
    assert (env.scene.height_scanner is None) == (terrain == "Flat")

    path = Path(env.scene.robot.spawn.asset_path)
    model = ElementTree.parse(path)
    mesh_dir = path.parent / model.find("compiler").attrib["meshdir"]
    for mesh in model.findall("asset/mesh"):
        assert (mesh_dir / mesh.attrib["file"]).is_file()
    joints = env.actions.joint_pos.joint_names
    assert len(joints) == 26
    assert set(joints) == {joint.attrib["name"] for joint in model.findall("worldbody//joint")}
    assert joints[-2:] == ["front_waist_yaw_joint", "rear_waist_yaw_joint"]
    assert env.actions.joint_pos.preserve_order
    for group in (env.observations.policy, env.observations.critic):
        for term in (group.joint_pos, group.joint_vel):
            assert term.params["asset_cfg"].joint_names == joints
            assert term.params["asset_cfg"].preserve_order

    assert path.name == "E1_Quadruped.xml"
    assert model.find("worldbody//body[@name='payload_link']") is None
    assert env.scene.robot.init_state.pos == (0.0, 0.0, 0.676)
    assert env.events.randomize_rigid_body_mass_base is None
    assert env.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names == ["^(?!quadruped_base$).*"]
    assert getattr(env.curriculum, "payload_levels", None) is None
    assert env.rewards.ang_vel_xy_l2.func is mdp.ang_vel_xy_l2
    assert env.rewards.ang_vel_xy_l2.weight == -0.05
    assert env.rewards.base_height_l2 is None
    assert getattr(env.rewards, "base_pitch_l2", None) is None
    assert getattr(env.rewards, "feet_lateral_range_l2", None) is None
