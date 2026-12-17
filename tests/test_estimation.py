"""P7 training pipeline without a simulator."""

import json

import numpy as np
import pytest
import torch
from e1_hourse.payload_estimation.data.dataset import load, windows
from e1_hourse.payload_estimation.neural.model import GRUEstimator
from e1_hourse.payload_estimation.static.regression import fit

from deploy.common.estimation.features import WIDTH


def test_whole_episodes(tmp_path):
    meta = {"signature": {"max_mass": 80}, "episodes": 3}
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    for i, name in enumerate(("train", "validation", "test")):
        folder = tmp_path / name
        folder.mkdir()
        np.savez(
            folder / "x.npz",
            episode_id=i,
            x=np.full((8, WIDTH), i, dtype=np.float32),
            moving=np.arange(8) >= 4,
            actual_mass=10 * i,
        )
    groups, _ = load(tmp_path)
    x, y, moving = windows(groups["train"] + groups["test"], 4, 2)
    assert x.shape == (6, 4, 139)
    np.testing.assert_array_equal(moving, [False, True, True] * 2)
    np.testing.assert_array_equal(x.mean(axis=(1, 2)) * 10, y)
    (tmp_path / "test/x.npz").write_bytes((tmp_path / "train/x.npz").read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        load(tmp_path)


def test_static_ignores_movement():
    sig = {"joint_names": [f"{i}_knee_joint" for i in range(4)], "max_mass": 80}
    episodes = []
    for kg in (0, 20, 50, 80):
        x = np.zeros((60, WIDTH))
        x[:, 87:91] = 0.01 + kg * 0.001
        x[50:] = 100
        episodes.append((x, kg, np.arange(60) >= 50))
    result = fit({"train": episodes, "validation": episodes, "test": episodes}, sig, "knee")
    assert result["test"]["mae_kg"] < 1e-8


def test_no_feedforward_ablation():
    model = GRUEstimator().eval()
    model.scale[-26:] = 0.0
    sample = torch.randn(2, 25, 139)
    out = model(sample)
    sample[:, :, -26:] = 100
    torch.testing.assert_close(out, model(sample))
    assert out.shape == (2, 1) and torch.all((out >= 0) & (out <= 1))
