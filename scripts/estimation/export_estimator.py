"""Export the selected GRU checkpoint with embedded normalization and a fixed history."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e1_hourse.payload_estimation.neural.model import GRUEstimator


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=Path("logs/estimation/gru/v1/best.pt"))
    ap.add_argument("--output", type=Path, default=Path("outputs/estimation/neural"))
    ap.add_argument("--runtime-python", type=Path, default=Path(".venv-deploy/bin/python"))
    args = ap.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = GRUEstimator()
    model.load_state_dict(state["model"])
    model.eval()
    meta = state["meta"]
    shape = (1, meta["history"], meta["signature"]["width"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as d, torch.no_grad():
        folder = Path(d) / "package"
        folder.mkdir()
        path = folder / "estimator.onnx"
        torch.onnx.export(
            model,
            torch.zeros(shape),
            str(path),
            input_names=["history"],
            output_names=["ratio"],
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
        onnx.checker.check_model(str(path), full_check=True)
        # Test standardized examples of different magnitudes via the actual deployment interpreter.
        torch.manual_seed(7)
        samples = model.mean + torch.randn(32, *shape[1:]) / model.scale.clamp_min(0.01)
        samples[0].zero_()
        reference = torch.cat([model(x[None]) for x in samples]).numpy()
        np.savez(Path(d) / "test.npz", samples=samples.numpy(), ref=reference)
        code = """
import numpy as np, onnxruntime as ort, sys
opts=ort.SessionOptions()
opts.intra_op_num_threads=1
s=ort.InferenceSession(sys.argv[1],opts,providers=['CPUExecutionProvider'])
z=np.load(sys.argv[2])
actual=np.concatenate([s.run(['ratio'],{'history':x[None]})[0] for x in z['samples']])
np.testing.assert_allclose(actual,z['ref'],rtol=1e-5,atol=1e-6,equal_nan=False)
print(np.max(np.abs(actual-z['ref'])))
"""
        err = float(
            subprocess.check_output([args.runtime_python, "-c", code, path, Path(d) / "test.npz"], text=True)
        )
        meta.update(
            onnx=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), epoch=state["epoch"]
        )
        (folder / "estimator_config.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
        report = {"max_abs_ratio": err, "cases": 32, "passed": True}
        (folder / "verification.json").write_text(json.dumps(report, indent=2))
        folder.rename(args.output)
        print(report)


if __name__ == "__main__":
    main()
