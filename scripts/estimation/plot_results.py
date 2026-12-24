"""Plot P3 closed-loop or fixed-input sensitivity results from one experiment directory."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root):
    with (root / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    masses = sorted({float(r["actual_kg"]) for r in rows})
    summary = {}
    for method in methods:
        subset = [r for r in rows if r["method"] == method]
        done = [r for r in subset if r["status"] == "complete"]
        avg = (
            {k: float(np.mean([float(r[k]) for r in done])) for k in ["mae_kg", "velocity_rmse", "yaw_rmse"]}
            if done
            else {}
        )
        summary[method] = {"trials": len(subset), "complete": len(done), "completed_means": avg}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    if methods == ["fixed"]:
        hints = sorted({float(r["initial_kg"]) for r in rows})
        for ax, key, label in zip(
            axes, ["status", "velocity_rmse"], ["Completion (%)", "XY velocity RMSE on completions (m/s)"]
        ):
            grid = np.full((len(masses), len(hints)), np.nan)
            for i, m in enumerate(masses):
                for j, h in enumerate(hints):
                    group = [r for r in rows if float(r["actual_kg"]) == m and float(r["initial_kg"]) == h]
                    values = (
                        [100.0 * (r[key] == "complete") for r in group]
                        if key == "status"
                        else [float(r[key]) for r in group if r["status"] == "complete"]
                    )
                    if values:
                        grid[i, j] = np.mean(values)
            im = ax.imshow(
                grid,
                origin="lower",
                aspect="auto",
                cmap="viridis" if key == "status" else "magma",
                **({"vmin": 0, "vmax": 100} if key == "status" else {}),
            )
            ax.set_facecolor("#dce3e9")
            ax.set_xticks(range(len(hints)), labels=[f"{v:g}" for v in hints])
            ax.set_yticks(range(len(masses)), labels=[f"{v:g}" for v in masses])
            ax.set(ylabel="Physical load (kg)", xlabel="Policy mass (kg)", title=label)
            fig.colorbar(im, ax=ax, shrink=0.8)
    else:
        for ax, key, label in zip(
            axes, ["mae_kg", "velocity_rmse"], ["Mass MAE (kg)", "XY velocity RMSE (m/s)"]
        ):
            for method in methods:
                values = []
                for m in masses:
                    group = [
                        float(r[key])
                        for r in rows
                        if float(r["actual_kg"]) == m and r["method"] == method and r["status"] == "complete"
                    ]
                    values.append(np.mean(group) if group else np.nan)
                report = summary[method]
                ax.plot(
                    masses, values, marker="o", label=f"{method} ({report['complete']}/{report['trials']})"
                )
            ax.set(xlabel="Physical load (kg)", ylabel=label, title="Completed trials only")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    fig.savefig(root / "comparison.png", dpi=170)
    plt.close(fig)
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(root, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    for directory in parser.parse_args().directories:
        plot(directory)
