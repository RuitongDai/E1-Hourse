"""Exercise the real SDK protocol using an in-memory channel with real protobuf encoding."""

import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import yaml

import deploy.sim2real.main as app
from deploy.sim2real.joint_mapping import Mapping
from deploy.sim2real.safety import FeedbackClock, filter_events

grpc = pytest.importorskip("grpc")
msg = pytest.importorskip("droidup.api.droidup_msg_pb2")
service = pytest.importorskip("droidup.api.leg_service_pb2_grpc")


class Leg(service.LegServiceServicer):
    def __init__(self, settings):
        self.config = msg.DroidConfigs(joint_name=settings["sdk_order"], pmin=[-90] * 13, pmax=[90] * 13)
        self.writes = []
        self.reads = 0
        self.fail = False

    def GetLegConfig(self, request, context):
        return self.config

    def GetLegState(self, request, context):
        self.reads += 1
        return msg.DroidStateResponse(
            position=np.arange(13) * 0.01,
            velocity=[0.02] * 13,
            system_tic=self.reads,
            imu_stamp=self.reads + 100,
            imu_euler=[0, math.pi / 2, 0],
            imu_gyro=[0.1, 0.2, 0.3],
        )

    def SetLegCommand(self, request, context):
        self.writes.append(request)
        if self.fail and len(self.writes) == 1:
            raise ConnectionError("injected failure")
        return msg.Empty()


class MemoryChannel:
    """Use SDK-generated serializers and server handlers without network sockets."""

    def __init__(self, leg):
        service.add_LegServiceServicer_to_server(leg, self)

    def add_generic_rpc_handlers(self, handlers):
        pass

    def add_registered_method_handlers(self, name, handlers):
        self.handlers = handlers

    def unary_unary(self, path, request_serializer, response_deserializer, **kwargs):
        handler = self.handlers[path.split("/")[-1]]

        def rpc(request, timeout):
            assert timeout > 0
            decoded = handler.request_deserializer(request_serializer(request))
            reply = handler.unary_unary(decoded, None)
            return response_deserializer(handler.response_serializer(reply))

        return rpc

    def unary_stream(self, *args, **kwargs):
        return None

    stream_unary = stream_stream = unary_stream


@pytest.fixture
def rig(tmp_path, monkeypatch):
    settings = yaml.safe_load(app.CONFIG.read_text())
    path = tmp_path / "mock.json"
    legs = {module: Leg(settings) for module in ("front", "rear")}
    for module in legs:
        settings[module]["address"] = module
    path.write_text(json.dumps(settings))
    monkeypatch.setattr(grpc, "insecure_channel", lambda name: nullcontext(MemoryChannel(legs[name])))

    class Ready:
        def result(self, timeout):
            assert timeout > 0

    monkeypatch.setattr(grpc, "channel_ready_future", lambda channel: Ready())
    yield ["--config", str(path), "--policy", str(app.DEFAULT_POLICY)], legs["front"], legs["rear"]


def test_offline_validation_and_invalid_modes(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected RPC channel")

    monkeypatch.setattr(grpc, "insecure_channel", unexpected)
    app.main(["--validate-policy-only"])
    with pytest.raises(SystemExit):
        app.main(["--shadow", "--control"])
    with pytest.raises(SystemExit):
        app.main(["--control", "--policy", str(app.DEFAULT_POLICY), "--command", "0", "0", "0"])


def test_default_and_shadow_never_write(rig, tmp_path):
    args, front, rear = rig
    log = tmp_path / "read.jsonl"
    app.main([*args, "--read-only", "--log", str(log)])
    row = json.loads(log.read_text())
    assert row["mode"] == "read-only" and front.reads == rear.reads == 1
    assert len(row["obs"]) == 116 and len(row["raw_actions"]) == 52
    np.testing.assert_allclose(row["gravity"], [0, 0, -1], atol=1e-6)
    np.testing.assert_allclose(row["gyro"], [0.3, 0.2, -0.1])
    np.testing.assert_allclose(np.array(row["q"])[[0, 6, 12, 18, 24, 25]], [0.06, 0, 0.06, 0, -0.12, -0.12])
    assert row["dq"][-1] == pytest.approx(-0.02)
    np.testing.assert_array_equal(row["feedforward"], 0)
    with pytest.raises(FileExistsError):
        app.main([*args, "--read-only", "--log", str(log)])
    log = tmp_path / "shadow.jsonl"
    app.main(
        [
            *args,
            "--shadow",
            "--mass-mode",
            "fixed",
            "--payload",
            "40",
            "--duration",
            "0.14",
            "--command",
            ".4",
            "0",
            "0",
            "--log",
            str(log),
        ]
    )
    rows = [json.loads(s) for s in log.read_text().splitlines()]
    assert len(rows) >= 2 and rows[1]["advanced"]
    assert rows[0]["obs"][-1] == 0.5
    np.testing.assert_array_equal(rows[1]["obs"][61:87], rows[0]["raw_actions"][:26])
    np.testing.assert_array_equal(rows[1]["obs"][89:115], rows[0]["raw_actions"][26:])
    assert np.any(rows[0]["feedforward"])
    assert rows[0]["modules"]["rear"]["feedforward"][-1] == -rows[0]["feedforward"][-1]
    assert not front.writes and not rear.writes


def test_monitor_is_rear_only(rig):
    args, front, rear = rig
    app.main([*args, "--monitor-imu", "--policy", "missing", "--duration", ".06"])
    assert rear.reads and not front.reads and not front.writes and not rear.writes


def test_mapping_and_limits(rig):
    args, front, _ = rig
    settings = json.loads(Path(args[1]).read_text())
    settings["front"]["joint_offsets_rad"] = {"mwr": 0.1}
    names = yaml.safe_load((app.DEFAULT_POLICY / "policy_config.yaml").read_text())["joint_names"]
    mapping = Mapping.from_device(settings, "front", names, front.config)
    pos, ff, clipped = mapping.encode(np.arange(26) * 0.05, np.ones(26))
    assert pos[-1] == pytest.approx(-1.1) and ff[-1] == -1 and not clipped
    assert mapping.encode(np.full(26, 3.0), np.zeros(26))[2] == list(range(13))
    settings["front"]["policy_indices"][:2] = [7, 6]
    with pytest.raises(ValueError, match="policy_indices"):
        Mapping.from_device(settings, "front", names, front.config)
    front.config.joint_name[0] = "invalid"
    with pytest.raises(ValueError, match="SDK joint"):
        Mapping.from_device(settings, "front", names, front.config)


def test_feedback_and_tilt():
    clock = FeedbackClock(0.1)
    assert not clock.check({"front": 0, "rear": 1}, 0.0)
    assert not clock.check({"front": 1, "rear": 1}, 0.02)
    assert clock.check({"front": 2, "rear": 2}, 0.04)
    with pytest.raises(RuntimeError, match="backwards"):
        clock.check({"front": 1, "rear": 3}, 0.05)
    with pytest.raises(RuntimeError, match="gap"):
        clock.check({"front": 2, "rear": 2}, 0.15)
    assert not filter_events({"stand"}, False, [0, 0, -1], False)
    assert not filter_events({"damp"}, True, [0, 0, -1], False)
    assert filter_events({"start"}, True, [1, 0, 0], True) == {"damp"}


def fake_pad(monkeypatch, events):
    class Pad:
        def read(self):
            return np.zeros(3), next(events, {"exit"})

    monkeypatch.setattr(app, "Gamepad", lambda *_: nullcontext(Pad()))


@pytest.mark.parametrize("mode", ["shadow", "control"])
def test_gamepad_paths(monkeypatch, rig, tmp_path, mode):
    args, front, rear = rig
    cfg = yaml.safe_load(app.CONTROL.read_text())
    cfg.update(stand_duration_s=0.02, action_ramp_s=0.02, feedforward_verified=True)
    config = tmp_path / "test.yaml"
    config.write_text(yaml.safe_dump(cfg))
    fake_pad(monkeypatch, iter([set(), set(), {"start"}, {"stand"}, {"start"}, set(), {"damp"}, {"exit"}]))
    flags = ["--shadow", "--gamepad"] if mode == "shadow" else ["--control"]
    app.main(
        [*args, *flags, "--control-config", str(config), "--mass-mode", "fixed", "--payload", "40"]
    )
    for leg in (front, rear):
        if mode == "shadow":
            assert not leg.writes
            continue
        assert len(leg.writes) == 5
        assert all(len(w.position) == 13 for w in leg.writes)
        assert not any(leg.writes[0].torque)
        assert any(leg.writes[2].torque)
        for req in leg.writes[-2:]:
            assert not any(req.kp) and not any(req.torque) and all(req.kd)


def test_partial_write_cleanup(monkeypatch, rig):
    args, front, rear = rig
    rear.fail = True
    fake_pad(monkeypatch, iter([set(), set(), {"stand"}]))
    with pytest.raises(ConnectionError, match="injected failure"):
        app.main([*args, "--control"])
    for leg in (front, rear):
        assert len(leg.writes) == 2 and not any(leg.writes[-1].kp) and not any(leg.writes[-1].torque)


def test_exit_before_x_never_arms(monkeypatch, rig):
    args, front, rear = rig
    fake_pad(monkeypatch, iter([set(), {"damp"}, {"start"}, {"reset"}, {"exit"}]))
    app.main([*args, "--control"])
    assert not front.writes and not rear.writes


def test_damping_on_feedback_loss(monkeypatch, rig):
    args, front, rear = rig
    fake_pad(monkeypatch, iter([set(), set(), {"stand"}, set()]))
    original = rear.GetLegState

    def bad_state(req, ctx):
        state = original(req, ctx)
        if rear.reads == 3:
            state.imu_stamp = 0
        return state

    monkeypatch.setattr(rear, "GetLegState", bad_state)
    with pytest.raises(RuntimeError, match="rear_imu timestamp"):
        app.main([*args, "--control"])
    for leg in (front, rear):
        assert len(leg.writes) == 2 and not any(leg.writes[-1].kp)


@pytest.mark.skip(reason="Static estimation is not part of the current deployment")
def test_stationary_shadow_waits_without_writes(rig, tmp_path):
    args, front, rear = rig
    log = tmp_path / "shadow_static.jsonl"
    app.main([*args, "--shadow", "--estimator", "static", "--duration", ".1", "--log", str(log)])
    rows = [json.loads(s) for s in log.read_text().splitlines()]
    assert rows and all(row["state"] == "WAIT_STAND" and not row["estimate_ready"] for row in rows)
    assert not front.writes and not rear.writes


@pytest.mark.parametrize("mode", ["fixed", "static", "neural", "hybrid"])
def test_unverified_control_rejected_before_connecting(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(grpc, "insecure_channel", lambda *a: pytest.fail("unexpected channel"))
    cfg = yaml.safe_load(app.CONTROL.read_text())
    cfg["feedforward_verified"] = False
    config = tmp_path / "control_real.yaml"
    config.write_text(yaml.safe_dump(cfg))
    args = ["--control", "--policy", str(app.DEFAULT_POLICY), "--control-config", str(config)]
    args += ["--mass-mode", "fixed", "--payload", "40"] if mode == "fixed" else ["--mass-mode", mode]
    with pytest.raises(ValueError, match="feedforward"):
        app.main(args)


@pytest.mark.skipif(not Path("outputs/estimation/neural/estimator.onnx").exists(), reason="Requires P3")
def test_automatic_control_with_memory_devices(rig, monkeypatch, tmp_path):
    from deploy.common.estimation.manager import Estimator
    from deploy.common.policy import Policy

    args, front, rear = rig
    cfg = yaml.safe_load(app.CONTROL.read_text())
    cfg.update(stand_duration_s=0.02, action_ramp_s=0.02, feedforward_verified=True)
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(cfg))
    settings = yaml.safe_load(app.CONFIG.read_text())
    policy = Policy(app.DEFAULT_POLICY, 0)
    for leg, name in [(front, "front"), (rear, "rear")]:
        mapping = Mapping.from_device(settings, name, policy.names, leg.config)
        q, _, _ = mapping.encode(policy.default_joint_positions, np.zeros(26))

        def get_state(req, ctx, old=leg.GetLegState, q=q):
            state = old(req, ctx)
            state.position[:] = q.tolist()
            state.imu_gyro[:] = [0.0, 0.0, 0.0]
            return state

        monkeypatch.setattr(leg, "GetLegState", get_state)
    # Feed a nonzero GRU prediction only after standby initialized at zero.
    monkeypatch.setattr(Estimator, "predict_neural", lambda self: 40.0 if self.ready else 0.0)
    fake_pad(
        monkeypatch, iter([set(), set(), {"stand"}, {"start"}] + [set()] * 49 + [{"start"}, set(), {"exit"}])
    )
    app.main([*args, "--control", "--control-config", str(path), "--mass-mode", "neural"])
    for leg in (front, rear):
        assert all(not any(m.torque) for m in leg.writes[:-2])
        assert any(leg.writes[-2].torque)
        assert not any(leg.writes[-1].torque) and not any(leg.writes[-1].kp)
