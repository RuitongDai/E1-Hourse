"""Estimate kg using only past control targets and observable feedback. No simulator imports."""

import hashlib
from collections import deque
from pathlib import Path

import numpy as np
import yaml

from .features import ERROR, SPEED, WIDTH, features, signature, static_features

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/estimation.yaml"


def add_options(parser):
    parser.add_argument(
        "--mass-mode",
        "--estimator",
        dest="estimator",
        choices=["fixed", "static", "neural", "hybrid"],
        default="fixed",
    )
    parser.add_argument("--estimation-config", type=Path, default=DEFAULT_CONFIG)


class Estimator:
    def __init__(self, policy, method, config_path=DEFAULT_CONFIG):
        if method not in ("static", "neural", "hybrid"):
            raise ValueError("Expected an automatic estimation mode")
        self.method = method
        self.cfg = cfg = yaml.safe_load(config_path.read_text())
        self.maximum = policy.max_mass
        self.home = policy.default_joint_positions
        self.window = cfg["stand_window"]
        if (
            type(self.window) is not int
            or self.window < 1
            or not (0 < cfg["filter_alpha"] <= 1 and 0 <= cfg["empty_kg"] < self.maximum)
        ):
            raise ValueError("Invalid estimator window, filtering or empty-load threshold")
        for key in (
            "max_home_error_rad",
            "max_joint_speed_rad_s",
            "max_gyro_rad_s",
            "max_change_kg_s",
            "hybrid_max_adjustment_kg",
        ):
            if not 0 < cfg[key] < np.inf:
                raise ValueError(f"Invalid {key}")
        self.max_delta = cfg["max_change_kg_s"] * policy.dt
        self.session = None
        for name in ["static", "neural"] if method == "hybrid" else [method]:
            path = config_path.parent / cfg[name]
            meta = yaml.safe_load(path.read_text())
            if meta["signature"] != signature(policy):
                raise ValueError(f"Estimator policy, timing or features mismatch: {path}")
            if name == "static":
                self.static = meta
                if meta["window"] != self.window:
                    raise ValueError("Static window differs from calibration")
            else:
                import onnxruntime as ort

                graph = path.parent / meta["onnx"]
                model_bytes = graph.read_bytes()
                if hashlib.sha256(model_bytes).hexdigest() != meta["sha256"]:
                    raise ValueError("Estimator ONNX hash mismatch")
                self.history = meta["history"]
                if not 1 <= self.history <= self.window:
                    raise ValueError("History must fit in standby window")
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = opts.inter_op_num_threads = 1
                self.session = ort.InferenceSession(model_bytes, opts, providers=["CPUExecutionProvider"])
                (inp,) = self.session.get_inputs()
                (out,) = self.session.get_outputs()
                if (
                    inp.name != "history"
                    or inp.shape != [1, self.history, WIDTH]
                    or out.name != "ratio"
                    or out.shape != [1, 1]
                ):
                    raise ValueError("Estimator ONNX interface mismatch")
        self.frames = deque(maxlen=self.window)
        self.reset()

    def reset(self):
        self.frames.clear()
        self.initial = None
        self.raw = None
        self.kg = 0.0
        self.last = (self.home, np.zeros(26))

    @property
    def ready(self):
        return self.initial is not None

    def predict_neural(self):
        x = np.stack(list(self.frames)[-self.history :])
        y = self.session.run(["ratio"], {"history": x[None]})[0].item()
        if not 0 <= y <= 1:
            raise ValueError("Invalid estimated mass ratio")
        return y * self.maximum

    def quiet(self, frame):
        return (
            np.max(np.abs(frame[ERROR])) <= self.cfg["max_home_error_rad"]
            and np.max(np.abs(frame[SPEED])) <= self.cfg["max_joint_speed_rad_s"]
            and np.linalg.norm(frame[:3]) <= self.cfg["max_gyro_rad_s"]
            and -frame[5] > 0.95
        )

    def standby(self, feedback, start=False) -> bool:
        """Update the stationary estimate and return whether to accept this start event."""
        # Only consecutive quiet samples while the commanded pose is home.
        frame = features(feedback, np.zeros(3), *self.last)
        if not self.quiet(frame):
            self.reset()
            return False
        # The first walking observation will include this frame and the new command.
        if start and self.ready:
            return True
        self.frames.append(frame)
        if len(self.frames) < self.window:
            return False
        if self.method == "neural":
            self.raw = self.predict_neural()
        else:
            m = self.static
            f = static_features(np.stack(self.frames), m["method"], m["knees"])
            self.raw = float(f @ np.asarray(m["coef"]) + m["intercept"])
        if not np.isfinite(self.raw):
            raise ValueError("Non-finite mass prediction")
        self.initial = self.kg = 0.0 if self.raw <= self.cfg["empty_kg"] else min(self.raw, self.maximum)
        return False

    def moving(self, feedback, command):
        if not self.ready:
            raise RuntimeError("Estimate the stationary load before moving")
        if self.session is None:
            return
        self.frames.append(features(feedback, command, *self.last))
        self.raw = self.predict_neural()
        # Payload is fixed over this walk. Preserve the empty-load gate until next standby.
        if self.initial == 0:
            return
        desired = self.raw
        if self.method == "hybrid":
            radius = self.cfg["hybrid_max_adjustment_kg"]
            desired = np.clip(desired, self.initial - radius, self.initial + radius)
        diff = self.cfg["filter_alpha"] * (desired - self.kg)
        self.kg = float(np.clip(self.kg + np.clip(diff, -self.max_delta, self.max_delta), 0, self.maximum))
