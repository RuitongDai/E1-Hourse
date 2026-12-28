"""Compare the packaged ONNX and TorchScript against separate deterministic P1/P2 actors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

if __package__:
    from .benchmark import session
    from .combined_policy import load_models, postprocess, sha256
    from .training_config import training_config
else:
    from benchmark import session
    from combined_policy import load_models, postprocess, sha256
    from training_config import training_config


ATOL, RTOL = 1e-5, 1e-4


def compare(stats, name, result, ref):
    if result.shape != (1, 52) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError(f"{name}: expected 52 finite FP32 values")
    np.testing.assert_allclose(result, ref, rtol=RTOL, atol=ATOL, equal_nan=False, err_msg=name)
    error = np.abs(result - ref)
    for label, part in (("p1", error[:, :26]), ("p2", error[:, 26:])):
        key = f"{name}_{label}_max_abs"
        stats[key] = max(stats.get(key, 0.), float(np.max(part)))


@torch.inference_mode()
def verify_package(directory, checkpoint=None, nominal=None, frames=1000):
    if frames <= 0:
        raise ValueError("Use a positive frame count")
    cfg = yaml.safe_load((directory / "policy_config.yaml").read_text())
    source, policy = cfg["source"], cfg["policy"]
    checkpoint = checkpoint or Path(source["checkpoint"])
    if nominal is None and Path(source["nominal"]).is_file():
        nominal = Path(source["nominal"])
    graph = directory / policy["onnx"]
    jit = directory / policy["torchscript"]
    if sha256(graph) != policy["onnx_sha256"] or sha256(jit) != policy["torchscript_sha256"]:
        raise ValueError("Exported file hash mismatch")
    expected = training_config(checkpoint, nominal)
    nominal = Path(expected["source"]["nominal"])
    for section, value in expected.items():
        if section == "source":
            continue  # The caller may have relocated either source model.
        if section == "policy":
            if any(policy[key] != item for key, item in value.items()):
                raise ValueError("Unexpected policy interface")
        elif value != cfg[section]:
            raise ValueError(f"Configuration mismatch: {section}")
    model, p1 = load_models(checkpoint, nominal, cfg)
    p2 = model.payload
    # If play already exported the standalone actor, use it as a second independent reference.
    original = checkpoint.parent / "exported" / checkpoint.name.replace("model_", "policy_", 1)
    if original.is_file():
        standalone = torch.jit.load(str(original), map_location="cpu").eval()
        for name, value in p2.state_dict().items():
            if not torch.equal(standalone.state_dict()["mlp." + name], value):
                raise ValueError(f"Stale P2 export: {original}")
        p2 = standalone

    def reference(x):
        obs = torch.from_numpy(x)
        base = p1(obs[:, :89])
        payload = p2(torch.cat([obs[:, :89], base, obs[:, 89:115], obs[:, 115:116]], dim=1))
        return torch.cat((base, payload), dim=1).numpy()

    infer, engine = session(graph)
    script = torch.jit.load(str(jit), map_location="cpu").eval()
    runners = {"onnx": infer, "torchscript": lambda x: script(torch.from_numpy(x)).numpy()}
    max_mass = cfg["payload"]["max_mass"]
    loads = np.linspace(0, max_mass, 5)
    rng = np.random.default_rng(7)
    stats = {}
    for _ in range(32):
        x = rng.normal(0., 0.4, (1, 116)).astype(np.float32)
        x[:, 3:6] = [0., 0., -1.]
        angle = rng.uniform(0, 2 * np.pi)
        x[0, 87:89] = np.sin(angle), np.cos(angle)
        invariant = {}
        for kg in loads:
            x[:, -1] = kg / max_mass
            ref = reference(x)
            for name, run in runners.items():
                result = run(x)
                compare(stats, name + "_single", result, ref)
                base = result[:, :26]
                np.testing.assert_allclose(base, invariant.setdefault(name, base.copy()), atol=ATOL, rtol=RTOL)
                target, residual = postprocess(result, x[:, -1:], cfg)
                if not np.isfinite(target).all() or not np.isfinite(residual).all():
                    raise ValueError("Invalid control targets")
                if kg == 0 and residual.any():
                    raise ValueError("Nonzero compensation at zero load")

    # Drive each engine with its own history. The sensor stream is synthetic, not a dynamics rollout.
    histories = {name: np.zeros((1, 52), dtype=np.float32) for name in ("reference", *runners)}
    obs = cfg["observation"]["last_nominal_action"]
    x = np.zeros((1, 116), dtype=np.float32)
    x[0, 5] = -1
    x[0, 6] = 0.4
    for t in range(frames):
        angle = 2 * np.pi * t * cfg["control"]["policy_dt"] * cfg["gait_clock"]["frequency"]
        x[0, 87:89] = np.sin(angle), np.cos(angle)
        x[0, 9:61] = 0.05 * np.sin(0.12 * t + np.arange(52))
        x[0, -1] = loads[t * len(loads) // frames] / max_mass
        for name, run in (("reference", reference), *runners.items()):
            history = histories[name]
            x[:, 61:87] = np.clip(history[:, :26], *obs["clip"]) * obs["scale"]
            x[:, 89:115] = history[:, 26:]
            histories[name] = run(x)
            if name != "reference":
                compare(stats, name + "_sequence", histories[name], histories["reference"])
    report = dict(passed=True, backend=engine, atol=ATOL, rtol=RTOL, seed=7, synthetic_frames=frames,
                  fixed_mass_kg=loads.tolist(), single_frame_cases=32 * len(loads),
                  p1_mass_invariant=True, zero_mass_gate=True, standalone_p2=original.is_file(),
                  onnx_sha256=policy["onnx_sha256"], errors=stats)
    (directory / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--nominal", type=Path)
    parser.add_argument("--frames", type=int, default=1000)
    torch.set_num_threads(1)
    verify_package(**vars(parser.parse_args()))
