"""Pack the frozen E1 gait and a position-residual P2 checkpoint into one ONNX package."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
import yaml

if __package__:
    from .combined_policy import load_models, sha256
    from .export_combined import write_onnx
    from .training_config import training_config
else:
    from combined_policy import load_models, sha256
    from export_combined import write_onnx
    from training_config import training_config


def export(checkpoint, nominal=None, output=None, verify=False, benchmark=False, runtime_python=None):
    checkpoint = checkpoint.resolve()
    if not checkpoint.stem.startswith("model_") or not checkpoint.stem[6:].isdigit():
        raise ValueError("Pass a position-residual checkpoint named model_N.pt, not an exported actor")
    dest = output or Path("outputs/policies_position") / checkpoint.parent.name / checkpoint.stem
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError(f"Choose a new --output directory to preserve {dest}")

    cfg = training_config(checkpoint, nominal, residual_type="position")
    cfg["residual_type"] = "position"
    nominal = Path(cfg["source"]["nominal"])
    model, _ = load_models(checkpoint, nominal, cfg)
    stem = "combined_position_policy_" + checkpoint.stem[6:]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp).resolve()
        stage = work / "package"
        stage.mkdir()
        graph = stage / (stem + ".onnx")
        jit = stage / (stem + ".pt")
        write_onnx(model, 116, graph)
        torch.jit.script(model).save(str(jit))
        cfg["policy"].update(
            onnx=graph.name,
            torchscript=jit.name,
            onnx_sha256=sha256(graph),
            torchscript_sha256=sha256(jit),
        )
        (stage / "policy_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        if verify:
            if __package__:
                from .verify_position_combined import verify_package
            else:
                from verify_position_combined import verify_package
            verify_package(stage)
        if benchmark:
            base = work / "nominal.onnx"
            payload = work / "payload.onnx"
            write_onnx(model.nominal, 89, base)
            write_onnx(model.payload, 142, payload)
            python = runtime_python.absolute() if runtime_python else sys.executable
            subprocess.run(
                [
                    str(python),
                    str(Path(__file__).resolve().with_name("benchmark.py")),
                    "--model",
                    str(graph),
                    "--nominal",
                    str(base),
                    "--payload",
                    str(payload),
                ],
                check=True,
                cwd=work,
            )
        stage.rename(dest)
    print(f"Exported {dest.resolve()}")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Position-residual model_N.pt")
    parser.add_argument("--nominal", type=Path, help="Original P1 TorchScript (default: P2 params/env.yaml)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--runtime-python", type=Path)
    torch.set_num_threads(1)
    export(**vars(parser.parse_args()))
