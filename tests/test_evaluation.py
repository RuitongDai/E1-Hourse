"""Offline metric checks and an opt-in, asset-independent end-to-end test."""

import csv
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from scripts.evaluation.evaluate_payload import parse_args
from scripts.evaluation.metrics import RMS, read_csv, reduce_batch, summarize, write_csv


def test_first_episode_metrics():
    # The second world fails early. The third fails on the exact timeout tick.
    n = np.array([10, 4, 10, 10])
    sums = {name: np.zeros(4) for name in RMS}
    sums.update(height_m=n * 0.658, contacts=n * 2., slip=n * 0.1,
                velocity_sq=n * np.array([0.05, 0, 0, 0.12]) ** 2,
                height_error_sq=n * 0.002**2)
    for key in ("joint_error_sq", "power_abs_w", "residual_abs_nm", "over_limit_rate", "utilization"):
        sums[key] = np.tile((4 * n)[:, None], (1, 2)) * 0.25
    body, joints = reduce_batch(sums, np.ones((4, 2)), n, np.array([False, True, True, False]),
                                10, 0.02, 4, 0.1, 0.15)
    np.testing.assert_array_equal(body["survived"], [1, 0, 0, 1])
    np.testing.assert_array_equal(body["success"], [1, 0, 0, 0])
    np.testing.assert_allclose(body["height_std_mm"], 2)
    np.testing.assert_allclose(body["foot_slip_mps"], 0.05)
    np.testing.assert_allclose(body["power_abs_w"], 0.5)
    np.testing.assert_allclose(joints["tracking_rmse_rad"], 0.5)
    rows = [dict(vx=0.4, vy=0, yaw=0, mode="nominal", payload_kg=80, seed=i, env_id=0,
                 **{k: x[i] for k, x in body.items()}) for i in range(4)]
    summary = summarize(rows)[0]
    assert summary["survival_rate"] == 0.5 and summary["success_rate"] == 0.25
    assert summary["velocity_rmse_mps"] == pytest.approx(0.085)
    assert np.isnan(summarize(rows[1:3])[0]["height_m"])


@pytest.mark.parametrize("invalid", [["--vx", "0.2"], ["--payloads", "81"], ["--seeds", "7", "7"],
                                      ["--duration", "0.011"], ["--num_envs", "0"]])
def test_reject_invalid_cases(tmp_path, invalid):
    with pytest.raises(SystemExit):
        parse_args(["--checkpoint", "model.pt", "--output", str(tmp_path), *invalid])


def test_empty_metrics_and_result_protection(tmp_path):
    path = tmp_path / "episodes.csv"
    write_csv(path, [dict(mode="nominal", survived=0, foot_slip_mps=np.nan, peak_utilization=0.9)])
    row = read_csv(path)[0]
    assert row["mode"] == "nominal" and row["survived"] == 0
    assert np.isnan(row["foot_slip_mps"]) and row["peak_utilization"] == 0.9
    with pytest.raises(SystemExit):
        parse_args(["--checkpoint", "model.pt", "--output", str(tmp_path)])


@pytest.mark.skipif(os.getenv("E1_NEWTON_TEST") != "1", reason="Requires Newton and MJCF importer")
def test_offline_evaluation(tmp_path):
    from rsl_rl.modules import MLP

    actor = MLP(142, 26, [256, 128, 64])
    state = {"mlp." + k: v for k, v in actor.state_dict().items()}
    state["distribution.std_param"] = torch.ones(26)
    checkpoint = tmp_path / "model.pt"
    torch.save({"actor_state_dict": state}, checkpoint)
    output = tmp_path / "report"
    scripts = Path(__file__).resolve().parents[1] / "scripts/evaluation"
    command = [sys.executable, str(scripts / "evaluate_payload.py"), "--checkpoint", str(checkpoint),
               "--output", str(output), "--local-plane", "--device", "cpu", "--num_envs", "2",
               "--seeds", "7", "--payloads", "0", "40", "--duration", "0.14"]
    subprocess.run(command, check=True)
    with (output / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and all(r["episodes"] == "2" for r in rows)
    assert all(float(r["residual_abs_nm"]) == 0 for r in rows[:3])
    assert float(rows[3]["residual_abs_nm"]) > 0
    assert rows[0]["height_m"] == rows[1]["height_m"]
    for file in (output / "trajectories").glob("*.npz"):
        with np.load(file) as trace:
            assert trace["q"].shape == (28, 26) and trace["foot_contact"].shape == (7, 4)
            np.testing.assert_allclose(trace["pd"] + trace["residual"], trace["requested"], atol=1e-5)
            np.testing.assert_allclose(trace["applied"], np.clip(trace["requested"], -trace["limits"],
                                                                  trace["limits"]), atol=1e-5)
            ankle = trace["joint_names"].tolist().index("front_right_ankle_pitch_joint")
            pd = 80 * (trace["target"] - trace["q"]) - 3 * trace["dq"]
            np.testing.assert_allclose(trace["pd"][:, ankle], pd[:, ankle], atol=1e-5)
    before = (output / "summary.csv").read_bytes()
    next((output / ".batches").glob("*kg40.0*episodes.csv")).unlink()
    result = subprocess.run([*command, "--resume", "--plot"], check=True, stdout=subprocess.PIPE, text=True)
    assert result.stdout.count("Reusing cmd") == 1
    assert before == (output / "summary.csv").read_bytes()
    assert len(list((output / "figures").glob("*.png"))) == 9
