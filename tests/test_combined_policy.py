"""Offline combined policy checks, with no training logs or simulator required."""

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import yaml

from scripts.export.combined_policy import CombinedPolicy, postprocess, sha256
from scripts.export.export_combined import export
from scripts.export.training_config import expand, resolve_nominal, training_config
from scripts.export.verify_combined import verify_package


@pytest.fixture
def checkpoint(tmp_path):
    from isaaclab.utils.io import dump_yaml
    from isaaclab_tasks.utils import resolve_task_config
    from rsl_rl.modules import MLP

    import e1_hourse.tasks.locomotion  # noqa: F401

    env, agent = resolve_task_config("RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload",
                                     "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"])
    for key, cfg in [("agent", agent), ("env", env)]:
        dump_yaml(str(tmp_path / "params" / f"{key}.yaml"), cfg)
    path = tmp_path / "model_42.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        actor = MLP(142, 26, agent.actor.hidden_dims)
    state = {"mlp." + name: p for name, p in actor.state_dict().items()}
    state["distribution.std_param"] = torch.ones(26)
    torch.save({"actor_state_dict": state, "iter": 42}, path)
    return path


def test_input_layout():
    class Base(torch.nn.Module):
        def forward(self, x):
            assert x.shape == (1, 89)
            return x[:, 61:87] * 2

    class Residual(torch.nn.Module):
        def forward(self, x):
            torch.testing.assert_close(x[:, :89], obs[:, :89])
            torch.testing.assert_close(x[:, 89:115], 2 * obs[:, 61:87])
            torch.testing.assert_close(x[:, 115:141], obs[:, 89:115])
            torch.testing.assert_close(x[:, 141:], obs[:, 115:])
            return x[:, 115:141] - 5

    obs = torch.arange(116, dtype=torch.float32).unsqueeze(0)
    output = CombinedPolicy(Base(), Residual())(obs)
    torch.testing.assert_close(output[:, :26], 2 * obs[:, 61:87])
    torch.testing.assert_close(output[:, 26:], obs[:, 89:115] - 5)


def test_frozen_policy_resolution(tmp_path, monkeypatch):
    from scripts.export import training_config as config

    monkeypatch.setattr(config, "ROOT", tmp_path)
    original = tmp_path / "source/e1_hourse/assets/E1_Quadruped/policies/walk_v2/policy_500.pt"
    original.parent.mkdir(parents=True)
    original.write_bytes(b"saved P1")
    copy = tmp_path / "copy.pt"
    copy.write_bytes(original.read_bytes())
    action = {"nominal_policy_path": str(original), "nominal_policy_sha256": sha256(original)}
    assert resolve_nominal(action) == original
    action["nominal_policy_path"] = str(Path("/workspace/E1-Hourse") / original.relative_to(tmp_path))
    assert resolve_nominal(action) == original
    original.write_bytes(b"different P1")
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_nominal(action)
    assert resolve_nominal(action, copy) == copy
    original.unlink()
    with pytest.raises(FileNotFoundError, match="--nominal"):
        resolve_nominal(action)
    with pytest.raises(FileNotFoundError, match="--nominal"):
        resolve_nominal(action, original)


def test_metadata_and_mass_gate(checkpoint):
    cfg = training_config(checkpoint)
    assert sha256(Path(cfg["source"]["nominal"])) == cfg["source"]["nominal_sha256"]
    assert cfg["joint_names"][4] == "front_right_ankle_pitch_joint"
    assert cfg["torque_limits"][4] == 36
    assert cfg["control"]["policy_dt"] == 0.02 and cfg["control"]["physics_dt"] == 0.005
    assert cfg["observation"]["last_payload_action"]["indices"] == [89, 115]
    assert cfg["gait_clock"] == dict(frequency=1.5, linear_threshold=0.1, angular_threshold=0.1)
    assert cfg["command_ranges"] == [[-0.6, 1.0], [-0.5, 0.5], [-0.5, 0.5]]
    assert cfg["observation"]["gait_clock"]["indices"] == [87, 89]
    assert cfg["observation"]["mass_ratio"]["indices"] == [115, 116]
    assert cfg["observation"]["mass_ratio"]["scale"] == 1/80
    actions = np.ones((1, 52), dtype=np.float32)
    target, empty = postprocess(actions, 0., cfg)
    assert target[0, 4] == pytest.approx(-0.25 + 0.1125)
    assert not empty.any()
    _, half = postprocess(actions, 0.5, cfg)
    assert half[0, 4] == pytest.approx(9 * np.tanh(1.))
    with pytest.raises(ValueError, match="one training parameter"):
        expand({".*": 0., "front.*": 1.}, cfg["joint_names"])
    with pytest.raises(ValueError, match="SHA-256"):
        training_config(checkpoint, checkpoint)


def test_package_roundtrip(checkpoint, tmp_path):
    directory = tmp_path / "output"
    export(checkpoint, output=directory, verify=True)
    assert {x.name for x in directory.iterdir()} == {
        "combined_policy_42.onnx", "combined_policy_42.pt", "verification.json", "policy_config.yaml"
    }
    model = onnx.load(directory / "combined_policy_42.onnx", load_external_data=False)
    assert len(model.graph.initializer) >= 16
    assert not any(t.external_data for t in model.graph.initializer)
    assert json.loads((directory / "verification.json").read_text())["passed"]
    with pytest.raises(FileExistsError):
        export(checkpoint, output=directory)
    config = directory / "policy_config.yaml"
    data = yaml.safe_load(config.read_text())
    data["action_scale"][4] += 0.25
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="action_scale"):
        verify_package(directory)
