"""Sim2Sim acceptance tests using the current clocked Walk package."""

import ctypes
from pathlib import Path

import numpy as np
import pytest
import yaml

from deploy.common.gamepad import Gamepad, GamepadDisconnected
from deploy.common.policy import Policy
from deploy.common.state_machine import State
from deploy.sim2sim.main import CONTROL, DEFAULT_POLICY, Simulation, main


@pytest.fixture
def cfg():
    return yaml.safe_load(CONTROL.read_text())


@pytest.mark.parametrize("kg", [0, 40, 80])
def test_walk_and_feedback(kg, cfg):
    p = Policy(DEFAULT_POLICY, kg)
    sim = Simulation(p, cfg)
    robot = sim.robot
    assert robot.model.opt.timestep == pytest.approx(0.0025)
    assert robot.model.npair == 28
    link = robot.model.body("payload_link")
    assert link.mass[0] == pytest.approx(max(kg, 1e-6))
    np.testing.assert_allclose(link.inertia, np.array([0.25, 0.50, 0.65]) * max(kg, 1e-6) / 60)
    assert robot.model.actuator(robot.motor_idx[0]).name == "front_right_hip_pitch"
    for i in range(400):
        events = {0: {"stand"}, 100: {"start"}}.get(i, set())
        sim.tick([0.4, 0, 0], events, record=True)
    assert robot.data.time == pytest.approx(8)
    assert sim.policy_steps == 300 and sim.min_height > 0.60
    assert robot.data.qpos[0] > 1.0
    a, b = sim.records[100:102]
    assert a["state"] == "LOCOMOTION"
    assert a["obs"][-1] == pytest.approx(kg / 80)
    np.testing.assert_array_equal(a["obs"][61:87], 0)
    np.testing.assert_array_equal(a["obs"][89:115], 0)
    np.testing.assert_array_equal(b["obs"][61:87], a["raw_actions"][:26])
    np.testing.assert_array_equal(b["obs"][89:115], a["raw_actions"][26:])
    np.testing.assert_allclose(a["obs"][:3], a["gyro"] * 0.25, atol=1e-6)
    np.testing.assert_allclose(a["obs"][9:35], a["q"] - p.default_joint_positions, atol=1e-6)
    np.testing.assert_allclose(a["obs"][35:61], a["dq"] * 0.05, atol=1e-6)
    gyro, gravity, q, dq = robot.feedback()
    target, ff = p.infer(gyro, gravity, np.zeros(3), q, dq)
    np.testing.assert_allclose(target, p.default_joint_positions + p.action_scale * p.history[:26])
    np.testing.assert_allclose(ff, kg / 80 * 0.5 * p.torque_limits * np.tanh(p.history[26:]))
    assert bool(np.any(ff)) == bool(kg)


def test_transitions_and_reset(cfg):
    policy = Policy(DEFAULT_POLICY, 40)
    sim = Simulation(policy, cfg)
    c = sim.controller

    def tick(*events):
        sim.tick([0.4, 0, 0], set(events))
        return c.state

    assert tick("start") == State.IDLE
    assert tick("stand") == tick("start") == State.STANDING
    for _ in range(98):
        tick()
    assert c.state == State.STANDBY
    assert tick("start") == State.LOCOMOTION
    assert np.any(policy.history)
    assert tick("stand") == State.STANDING
    assert not np.any(policy.history) and not np.any(c.command)
    assert tick("stand", "start", "damp") == State.DAMPING
    assert tick("start") == State.DAMPING
    assert tick("stand") == State.STANDING
    assert tick("reset") == State.IDLE
    assert sim.robot.data.time == 0.0
    assert tick("reset", "exit") == State.EXIT


def test_cli_and_recording(tmp_path):
    path = tmp_path / "run.npz"
    args = ["--headless", "--duration", "3.2", "--record", str(path)]
    main(args)
    with np.load(path) as data:
        assert data["obs"].shape == (160, 116)
        assert data["raw_actions"].shape == (160, 52)
        assert np.count_nonzero(data["state"] == "LOCOMOTION") == 10
    with pytest.raises(SystemExit):
        main(args)
    for invalid in [-1, 81, np.nan]:
        with pytest.raises(ValueError, match="payload"):
            Policy(DEFAULT_POLICY, invalid)


def test_sdl_virtual_gamepad(monkeypatch):
    """Exercise the same SDL instance as the Linux pygame wheel."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame as pg

    lib = next((Path(pg.__file__).parent.parent / "pygame.libs").glob("libSDL2-*.so*"), None)
    if lib is None:
        pytest.skip("SDL2 virtual pad test requires a Linux pygame wheel")
    sdl = ctypes.CDLL(str(lib))
    pg.display.init()
    pg.joystick.init()
    index = sdl.SDL_JoystickAttachVirtual(1, 6, 15, 0)
    assert index >= 0
    sdl.SDL_JoystickOpen.restype = ctypes.c_void_p
    joystick = ctypes.c_void_p(sdl.SDL_JoystickOpen(index))
    assert joystick
    with Gamepad(index) as pad:
        for button, event in [(2, "stand"), (0, "start"), (3, "damp"), (4, "reset"), (1, "exit")]:
            sdl.SDL_JoystickSetVirtualButton(joystick, button, 1)
            assert pad.read()[1] == {event}
            assert pad.read()[1] == set()
            sdl.SDL_JoystickSetVirtualButton(joystick, button, 0)
            pad.read()
        for axis, value in enumerate([32767, -32768, 100]):
            sdl.SDL_JoystickSetVirtualAxis(joystick, axis, value)
        np.testing.assert_array_equal(pad.read()[0], [1.0, -1.0, 0.0])
        sdl.SDL_JoystickSetVirtualAxis(joystick, 2, -16384)
        assert pad.read()[0][2] == pytest.approx(0.5)
        sdl.SDL_JoystickClose(joystick)
        sdl.SDL_JoystickDetachVirtual(index)
        with pytest.raises(GamepadDisconnected):
            pad.read()
