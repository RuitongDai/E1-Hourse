"""Pack the E1 frozen gait and a trained residual checkpoint into a single FP32 ONNX."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import onnx
import torch
import yaml

if __package__:
    from .combined_policy import load_models, sha256
    from .training_config import training_config
else:
    from combined_policy import load_models, sha256
    from training_config import training_config


def write_onnx(model, width, path):
    torch.onnx.export(model, (torch.zeros(1, width),), str(path), input_names=["obs"], output_names=["actions"],
                      opset_version=18, dynamo=True, external_data=False, verbose=False)
    graph = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(graph, full_check=True)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer):
        raise ValueError("ONNX weights must be embedded")
    for ports, size in [(graph.graph.input, width), (graph.graph.output, 52 if width == 116 else 26)]:
        tensor = ports[0].type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if len(ports) != 1 or tensor.elem_type != onnx.TensorProto.FLOAT or shape != [1, size]:
            raise ValueError(f"Invalid ONNX tensor contract for {path}")


def export(checkpoint, nominal=None, output=None, verify=False, benchmark=False, runtime_python=None):
    checkpoint = checkpoint.resolve()
    if not checkpoint.stem.startswith("model_") or not checkpoint.stem[6:].isdigit():
        raise ValueError("Pass a P2 training checkpoint named model_N.pt, not an exported actor")
    dest = output or Path("outputs/policies") / checkpoint.parent.name / checkpoint.stem
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError(f"Choose a new --output directory to preserve {dest}")
    cfg = training_config(checkpoint, nominal)
    nominal = Path(cfg["source"]["nominal"])
    model, _ = load_models(checkpoint, nominal, cfg)
    stem = "combined_policy_" + checkpoint.stem[6:]
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after all requested checks succeed. Never write into the training run.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp).resolve()
        stage = work / "package"
        stage.mkdir()
        graph = stage / (stem + ".onnx")
        jit = stage / (stem + ".pt")
        write_onnx(model, 116, graph)
        torch.jit.script(model).save(str(jit))
        cfg["policy"].update(onnx=graph.name, torchscript=jit.name, onnx_sha256=sha256(graph),
                             torchscript_sha256=sha256(jit))
        (stage / "policy_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        if verify:
            if __package__:
                from .verify_combined import verify_package
            else:
                from verify_combined import verify_package
            verify_package(stage)
        if benchmark:
            base = work / "nominal.onnx"
            payload = work / "payload.onnx"
            write_onnx(model.nominal, 89, base)
            write_onnx(model.payload, 142, payload)
            python = runtime_python.absolute() if runtime_python else sys.executable
            subprocess.run([str(python), str(Path(__file__).resolve().with_name("benchmark.py")),
                            "--model", str(graph), "--nominal", str(base), "--payload", str(payload)],
                           check=True, cwd=work)
        stage.rename(dest)
    print(f"Exported {dest.resolve()}")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="P2 model_N.pt alongside params/")
    parser.add_argument("--nominal", type=Path, help="Original P1 TorchScript (default: P2 params/env.yaml)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--runtime-python", type=Path, help="Optional Python with NumPy and ONNX Runtime for timing")
    torch.set_num_threads(1)
    export(**vars(parser.parse_args()))
