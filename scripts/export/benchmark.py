"""Measure CPU batch-one latency of one combined ONNX versus two serial ONNX sessions."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np


def session(path):
    try:
        import onnxruntime as ort
    except ImportError:
        import onnx
        from onnx.reference import ReferenceEvaluator

        model = onnx.load(path)
        runner = ReferenceEvaluator(model)
        name = model.graph.input[0].name
        backend = f"onnx.reference {onnx.__version__}"
    else:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        runner = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        name = runner.get_inputs()[0].name
        backend = f"onnxruntime {ort.__version__} CPUExecutionProvider"
    return lambda x: runner.run(None, {name: x})[0], backend


def benchmark(model, nominal, payload, runs=1000, warmup=100):
    if runs < 1 or warmup < 0:
        raise ValueError("Expected a positive run count and nonnegative warmup")
    combined, engine = session(model)
    p1, _ = session(nominal)
    p3, _ = session(payload)

    def serial(obs):
        base = p1(obs[:, :87])
        inputs = np.concatenate((obs[:, :87], base, obs[:, 87:]), axis=1)
        return np.concatenate((base, p3(inputs)), axis=1)

    rng = np.random.default_rng(42)
    inputs = rng.normal(0, 0.3, (64, 1, 114)).astype(np.float32)
    inputs[:, :, 113] = np.linspace(0, 1, len(inputs))[:, None]
    output = np.vstack([combined(x) for x in inputs])
    reference = np.vstack([serial(x) for x in inputs])
    if not np.isfinite(output).all() or output.shape != (64, 52):
        raise ValueError("Expected finite 52-column output")
    np.testing.assert_allclose(output, reference, atol=1e-5, rtol=1e-4, equal_nan=False)
    report = dict(backend=engine, platform=platform.platform(), python=platform.python_version(),
                  runs=runs, warmup=warmup, batch_size=1, combined_bytes=model.stat().st_size,
                  independent_max_abs_error=float(np.max(np.abs(output - reference))))
    times = {"combined": [], "two_sessions": []}
    calls = [("combined", combined), ("two_sessions", serial)]
    for i in range(warmup + runs):
        x = inputs[i % len(inputs)]
        for name, infer in calls:
            start = time.perf_counter_ns()
            infer(x)
            elapsed = time.perf_counter_ns() - start
            if i >= warmup:
                times[name].append(elapsed / 1e6)
        calls.reverse()
    for name, samples in times.items():
        report[name] = dict(mean_ms=float(np.mean(samples)), p95_ms=float(np.percentile(samples, 95)),
                            p99_ms=float(np.percentile(samples, 99)), max_ms=max(samples))
    path = model.parent / "benchmark.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "nominal", "payload"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    benchmark(**vars(parser.parse_args()))
