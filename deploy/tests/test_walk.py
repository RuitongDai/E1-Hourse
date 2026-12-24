"""Walk policy layout and state transitions, including on a checkout without training logs."""

import hashlib
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
import yaml

from deploy.common.estimation.features import signature
from deploy.common.policy import Policy
from deploy.common.state_machine import Controller, State
from deploy.sim2sim.main import CONTROL


@pytest.fixture
def walk(tmp_path, monkeypatch):
    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [SimpleNamespace(name="obs", shape=[1, 116], type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name="actions", shape=[1, 52], type="tensor(float)")]

        def run(self, outputs, feeds):
            x = feeds["obs"]
            assert x.shape == (1, 116) and x.dtype == np.float32
            return [np.concatenate([x[:, 61:87] + 1, x[:, 89:115] - 2], axis=1)]

    monkeypatch.setattr(ort, "InferenceSession", Session)
    (tmp_path / "fixture.onnx").write_bytes(b"fixture")
    cfg = {
        "policy": {
            "input_shape": [1, 116],
            "output_shape": [1, 52],
            "input_name": "obs",
            "output_name": "actions",
            "dtype": "float32",
            "outputs": {"nominal_raw": [0, 26], "payload_raw": [26, 52]},
            "onnx": "fixture.onnx",
            "onnx_sha256": hashlib.sha256(b"fixture").hexdigest(),
        },
        "joint_names": [f"joint_{i}" for i in range(26)],
        "default_joint_positions": [0.1] * 26,
        "default_joint_velocities": [0.0] * 26,
        "action_scale": [0.15] * 26,
        "stiffness": [200] * 26,
        "damping": [5] * 26,
        "torque_limits": [120] * 26,
        "gait_clock": {"frequency": 1.5, "linear_threshold": 0.1, "angular_threshold": 0.1},
        "command_ranges": [[-0.6, 1.0], [-0.5, 0.5], [-0.5, 0.5]],
        "control": {
            "policy_dt": 0.02,
            "physics_dt": 0.005,
            "decimation": 4,
            "velocity_target_radps": 0,
            "position_clip": [-100.0, 100.0],
        },
        "payload": {"max_mass": 80.0, "residual_torque_scale": 0.5},
        "observation": {},
    }
    fields = (
        "base_ang_vel",
        "projected_gravity",
        "velocity_commands",
        "joint_pos",
        "joint_vel",
        "last_nominal_action",
        "gait_clock",
        "last_payload_action",
        "mass_ratio",
    )
    start = 0
    for name, end in zip(fields, (3, 6, 9, 35, 61, 87, 89, 115, 116), strict=True):
        cfg["observation"][name] = {"indices": [start, end], "scale": 1.0, "clip": None}
        start = end
    cfg["observation"]["mass_ratio"].update(scale=1 / 80, clip=[0, 80])
    (tmp_path / "policy_config.yaml").write_text(yaml.safe_dump(cfg))
    return Policy(tmp_path, 40)


def test_history_and_clock(walk):
    p = walk

    def infer(cmd):
        return p.infer(np.zeros(3), [0, 0, -1], cmd, p.default_joint_positions, np.zeros(26))

    q, ff = infer([0, 0, -0.4])
    np.testing.assert_array_equal(p.obs[87:89], [0, 1])
    np.testing.assert_array_equal(p.obs[61:87], 0)
    np.testing.assert_array_equal(p.obs[89:115], 0)
    assert p.obs[115] == 0.5
    np.testing.assert_allclose(q, 0.25)
    np.testing.assert_allclose(ff, 30 * np.tanh(-2.0))
    p.set_mass(0)
    _, ff = infer([0.1, 0, -0.1])
    np.testing.assert_array_equal(p.obs[87:89], [0, 0])
    np.testing.assert_array_equal(p.obs[61:87], 1.0)
    np.testing.assert_array_equal(p.obs[89:115], -2.0)
    assert not np.any(ff)
    infer([0, 0.3, 0])
    angle = 2 * np.pi * 2 * 0.02 * 1.5
    np.testing.assert_allclose(p.obs[87:89], [np.sin(angle), np.cos(angle)])
    np.testing.assert_array_equal(p.obs[89:115], -4.0)
    assert signature(p)["gait_clock"] == p.gait_clock
    p.reset()
    assert not p.step and not np.any(p.history) and not np.any(p.obs)


def test_handset_and_ramp(walk):
    c = Controller(walk, yaml.safe_load(CONTROL.read_text()))
    np.testing.assert_allclose(c.commands.gamepad([-1, 1, -1]), [-0.6, 0.5, -0.5])
    with pytest.raises(ValueError, match="outside"):
        c.check_command([-0.61, 0, 0])
    c._enter(State.STANDBY)
    f = (np.zeros(3), np.array([0.0, 0.0, -1.0]), walk.default_joint_positions, np.zeros(26))
    for i in range(3):
        q, ff = c.tick(f, [0, 0, 0.5], {"start"} if i == 0 else set())
        assert bool(np.any(walk.obs[87:89])) == (i > 0)
        if i == 0:
            np.testing.assert_allclose(q, walk.default_joint_positions)
            assert not np.any(ff) and np.any(walk.history)
    _, ff = c.tick(f, [0, 0, 0], {"damp"})
    assert c.state == State.DAMPING and not walk.step and not np.any(ff)


def test_reject_corrupt_walk(walk, tmp_path):
    path = tmp_path / "policy_config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["gait_clock"]["frequency"] = 0
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="gait_clock"):
        Policy(tmp_path, 0)
