from pathlib import Path
from xml.etree import ElementTree

import pytest


@pytest.mark.parametrize("terrain", ["Flat", "Rough"])
def test_quadruped(terrain):
    from isaaclab_tasks.utils import resolve_task_config

    from e1_hourse.tasks.locomotion.mdp.payload_curriculum import PayloadCurriculum

    task = f"RobotLab-Isaac-Velocity-{terrain}-E1-Quadruped"
    env, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    env.validate()
    assert agent.experiment_name == f"e1_quadruped_{terrain.lower()}"
    assert agent.algorithm.class_name == "PPO"
    assert agent.max_iterations == (12000 if terrain == "Flat" else 20000)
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

    payload = model.find("worldbody//body[@name='payload_link']/inertial")
    assert env.curriculum.payload_levels.func is PayloadCurriculum
    params = env.curriculum.payload_levels.params
    event = env.events.randomize_rigid_body_mass_base
    assert event.mode == "reset"
    assert event.params["asset_cfg"].body_names == ["payload_link"]
    assert float(payload.attrib["mass"]) == params["nominal_mass"]
    assert event.params["mass_distribution_params"] == (
        params["min_payload"] / params["nominal_mass"],
        params["initial_max_payload"] / params["nominal_mass"],
    )
    assert params["target_max_payload"] == 80.0
