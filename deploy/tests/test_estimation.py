"""P3 deployment tests. No SDK calls or physical hardware needed."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from deploy.common.estimation.features import features
from deploy.common.estimation.manager import DEFAULT_CONFIG, Estimator
from deploy.common.policy import Policy
from deploy.common.state_machine import State
from deploy.sim2real import main as real
from deploy.sim2sim.main import CONTROL, DEFAULT_POLICY, Simulation, parse_args

assets = pytest.mark.skipif(
    not Path("outputs/estimation/neural/estimator.onnx").exists()
    or not Path("outputs/estimation/static/estimator.yaml").exists(),
    reason="Requires P3 artifacts",
)


def test_no_payload_in_features():
    feedback = (np.zeros(3), np.array([0.0, 0.0, -1.0]), np.arange(26.0), np.ones(26))
    frame = features(feedback, [0.4, 0, 0], np.arange(26.0) + 2, np.full(26, 3))
    assert frame.shape == (139,) and frame.dtype == np.float32
    np.testing.assert_array_equal(frame[87:113], -2)
    np.testing.assert_array_equal(frame[113:], 3)
    with pytest.raises(ValueError):
        features(feedback, [np.nan, 0, 0], np.zeros(26), np.zeros(26))


def test_mode_boundaries():
    for mode in ["static", "neural", "hybrid"]:
        with pytest.raises(ValueError, match="feedforward"):
            real.main(["--mass-mode", mode, "--control", "--policy", str(DEFAULT_POLICY)])
        with pytest.raises(SystemExit):
            real.parse_args(["--shadow", "--payload", "40", "--estimator", mode])
        with pytest.raises(SystemExit):
            parse_args(["--policy-mass", "10", "--estimator", mode])
    assert parse_args([]).estimator == "fixed"


def test_only_policy_mass_controls_observation_and_ff():
    p = Policy(DEFAULT_POLICY, 40)
    sim = Simulation(p, yaml.safe_load(CONTROL.read_text()), actual_mass=70)
    assert sim.robot.model.body("payload_link").mass[0] == 70
    gyro, g, q, dq = sim.robot.feedback()
    for kg in [0, 15.81, 80]:
        p.set_mass(kg)
        _, ff = p.infer(gyro, g, np.zeros(3), q, dq)
        assert p.obs[-1] == pytest.approx(kg / 80)
        np.testing.assert_allclose(
            ff, float(p.obs[-1]) * p.factor * p.torque_limits * np.tanh(p.history[26:])
        )
        assert sim.robot.actual_mass == 70


@assets
@pytest.mark.parametrize("mode", ["static", "neural", "hybrid"])
@pytest.mark.parametrize("actual", [0, 60])
def test_estimate_then_walk_and_reset(mode, actual):
    p = Policy(DEFAULT_POLICY, 0)
    e = Estimator(p, mode)
    sim = Simulation(p, yaml.safe_load(CONTROL.read_text()), actual_mass=actual, estimator=e)
    c = sim.controller

    def step(*events):
        sim.tick([0.4, 0, 0], set(events), record=True)

    step("stand")
    for _ in range(c.stand_steps - 1):
        step()
    step("start")
    assert not c.ready and c.state == State.STANDBY
    for _ in range(e.window - 1):
        step()
    assert c.ready and abs(p.mass - actual) < 3
    step("start")
    assert c.state == State.LOCOMOTION
    assert not np.any(sim.records[-1]["feedforward"])
    for _ in range(60):
        last = sim.records[-1]
        step()
        row = sim.records[-1]
        assert row["obs"][-1] == pytest.approx(row["policy_mass_kg"] / 80)
        if mode != "static":
            np.testing.assert_allclose(e.frames[-1][-26:], last["feedforward"], atol=1e-7)
            assert abs(row["policy_mass_kg"] - last["policy_mass_kg"]) <= e.max_delta + 1e-8
        else:
            assert p.mass == e.initial
        if not actual:
            assert p.mass == 0 and not np.any(row["feedforward"])
    step("reset")
    assert p.mass == 0 and not c.ready and not e.frames and not np.any(p.history)


@assets
def test_disturbance_invalidates_ready_and_model_mismatch(tmp_path):
    p = Policy(DEFAULT_POLICY, 0)
    e = Estimator(p, "static")
    f = (np.zeros(3), [0, 0, -1], p.default_joint_positions, np.zeros(26))
    for _ in range(e.window):
        e.standby(f)
    assert e.ready
    assert not e.standby((*f[:3], np.ones(26)), True)
    assert not e.ready
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    cfg["static"] = str((DEFAULT_CONFIG.parent / cfg["static"]).resolve())
    path = tmp_path / "estimation.yaml"
    path.write_text(yaml.safe_dump(cfg))
    p.actor_sha256 = "other"
    with pytest.raises(ValueError, match="mismatch"):
        Estimator(p, "static", path)
