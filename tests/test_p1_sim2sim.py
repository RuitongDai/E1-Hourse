"""Run with the deployment interpreter. No viewer, SDK or physical gamepad needed."""

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("mujoco")

from scripts import p1_sim2sim as p1


def test_select_numeric_latest_compatible_export(tmp_path, monkeypatch):
    for run, iteration in (("2026-01", 9999), ("2026-02", 500), ("2026-02", 1000), ("2026-03", 2000)):
        folder = tmp_path / run / "exported"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"policy_{iteration}.onnx").touch()

    def load(path, env_path):
        if path.stem == "policy_2000":
            raise ValueError("Old observation")
        return path

    monkeypatch.setattr(p1, "RUNS", tmp_path)
    monkeypatch.setattr(p1, "Walk", load)
    assert p1.load_walk() == tmp_path / "2026-02/exported/policy_1000.onnx"
    with pytest.raises(ValueError, match="Old observation"):
        p1.load_walk(tmp_path / "2026-03/exported/policy_2000.onnx")


@pytest.fixture
def walk():
    if not any(p1.RUNS.glob("*/exported/policy_*.onnx")):
        pytest.skip("No local P1 training run exported")
    return p1.load_walk()


def test_observation_clock_and_history(walk):
    def observe():
        return walk.observe(np.zeros(3), [0, 0, -1], walk.home, walk.dq0)

    assert observe().shape == (89,)
    np.testing.assert_array_equal(observe()[-2:], [0, 0])
    walk.command[2] = 0.4
    np.testing.assert_allclose(observe()[-2:], [0, 1])
    walk.step = 7
    walk.previous[:] = np.linspace(-1, 1, 26)
    angle = 2 * np.pi * 7 * walk.dt * walk.frequency
    np.testing.assert_allclose(observe()[-2:], [np.sin(angle), np.cos(angle)], atol=1e-6)
    np.testing.assert_allclose(observe()[61:87], walk.previous)


def test_walk_in_mujoco_and_reset(walk):
    sim = p1.Simulation(walk)
    neutral = np.zeros(3)
    sim.tick(neutral, {"start"})
    assert sim.state == "IDLE" and sim.data.time == 0
    sim.tick(neutral, {"stand"})
    for _ in range(round(2.1 / walk.dt)):
        sim.tick(neutral, set())
    assert sim.state == "STANDBY"
    sim.tick(neutral, {"start"})
    assert sim.state == "LOCOMOTION"
    for axes in ([0.4, 0, 0], [0, 0.6, 0], [0, 0, 0.8], [-0.6, 0, 0]):
        for _ in range(80):
            sim.tick(np.array(axes), set())
        assert sim.data.qpos[2] > 0.45
    assert walk.step == 321
    assert np.linalg.norm(sim.data.qpos[:2]) > 0.1
    sim.tick(neutral, {"damp"})
    assert sim.state == "DAMPING"
    sim.tick(neutral, {"reset"})
    assert sim.state == "IDLE" and sim.data.time == 0
    assert walk.step == 0 and not walk.previous.any() and not walk.command.any()
    sim.tick(neutral, {"exit", "reset"})
    assert sim.state == "EXIT"
