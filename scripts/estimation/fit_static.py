"""Fit stationary estimators and publish the validation-selected model."""

import argparse
import json
from pathlib import Path

import yaml
from e1_hourse.payload_estimation.data.dataset import DEFAULT_DATA, load
from e1_hourse.payload_estimation.static.regression import fit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--output", type=Path, default=Path("outputs/estimation/static"))
    ap.add_argument("--method", choices=["knee", "ridge", "multi", "auto"], default="auto")
    args = ap.parse_args()
    data, sig = load(args.dataset)
    fits = {method: fit(data, sig, method) for method in ["knee", "ridge", "multi"]}
    chosen = (
        min(fits, key=lambda k: fits[k]["validation"]["mae_kg"]) if args.method == "auto" else args.method
    )
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"selected": chosen}
    for name, result in fits.items():
        (args.output / f"{name}.yaml").write_text(yaml.safe_dump(result, sort_keys=False))
        report[name] = {k: result[k] for k in ["validation", "test"]}
    (args.output / "estimator.yaml").write_text(yaml.safe_dump(fits[chosen], sort_keys=False))
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
