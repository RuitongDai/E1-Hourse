"""All 26-joint vectors use policy order until the hardware boundary."""

from typing import NamedTuple

import numpy as np


def vector(x, size, label):
    value = np.asarray(x, dtype=np.float64)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Expected {size} finite values for {label}")
    return value


class Feedback(NamedTuple):
    gyro: np.ndarray
    gravity: np.ndarray
    q: np.ndarray
    dq: np.ndarray


class Targets(NamedTuple):
    position: np.ndarray
    feedforward: np.ndarray
