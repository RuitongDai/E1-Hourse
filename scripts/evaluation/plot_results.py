"""Render payload results offline, without constructing a simulator."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

if __package__:
    from .metrics import read_csv
else:
    from metrics import read_csv

COLORS = {"nominal": "#ba502d", "residual": "#007b83"}
LABELS = {"nominal": "P1 only", "residual": "P1 + P3"}
INK = "#172d40"
CHARTS = {
    "success_rate": ("First-episode outcomes", "survival_rate", "Survived (%)", "success_rate", "Task success (%)"),
    "velocity_tracking": ("Velocity tracking", "velocity_rmse_mps", "Planar RMSE (m/s)",
                          "yaw_rmse_radps", "Yaw rate RMSE (rad/s)"),
    "base_height": ("Base height", "height_m", "Mean height (m)", "height_std_mm", "Height variation (mm)"),
    "base_orientation": ("Base orientation", "pitch_rms_deg", "Pitch RMS (deg)", "roll_rms_deg", "Roll RMS (deg)"),
    "joint_tracking_error": ("Joint tracking and limits", "joint_rmse_rad", "Joint RMSE (rad)",
                             "over_limit_rate", "Requested above limit (%)"),
    "residual_torque": ("Compensation and power", "residual_abs_nm", "Mean |residual| (N m)",
                        "power_abs_w", "Total absolute mechanical power (W)"),
}


def finish(fig, path, title, note, legend=True):
    fig.suptitle(title, x=0.07, y=0.96, ha="left", fontsize=16, weight="bold", color=INK)
    fig.text(0.07, 0.025, note, color="#526778", fontsize=9)
    if legend:
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.97),
                   ncol=len(labels), frameon=False)
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def lines(path, rows, cfg, note):
    loads = sorted({r["payload_kg"] for r in rows})
    for name, (title, k1, label1, k2, label2) in CHARTS.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        fig.subplots_adjust(left=0.09, right=0.97, top=0.77, bottom=0.21, wspace=0.30)
        for ax, field, label in zip(axes, (k1, k2), (label1, label2)):
            for mode in cfg["modes"]:
                subset = sorted((r for r in rows if r["mode"] == mode), key=lambda r: r["payload_kg"])
                x = [r["payload_kg"] for r in subset]
                y = np.array([r[field] for r in subset]) * (100 if field.endswith("_rate") else 1)
                ax.plot(x, y, "o-" if mode == "residual" else "s--", lw=2, ms=5,
                        color=COLORS[mode], label=LABELS[mode])
            if name == "success_rate":
                ax.set_ylim(-4, 104)
            if field == "height_m":
                ax.axhline(cfg["target_height_m"], color="#798a98", ls=":", label="Target")
            if not any(np.isfinite(r[field]) for r in rows):
                ax.text(0.5, 0.5, "No completed episodes", ha="center", transform=ax.transAxes)
            ax.set(xlabel="Payload (kg)", xticks=loads)
            ax.set_title(label, loc="left", fontsize=11)
            ax.grid(axis="y", alpha=0.22)
        scope = "All trials" if name == "success_rate" else "Completed trials only"
        finish(fig, path / f"{name}.png", title, f"{note}   /   {scope}")


def heatmap(path, rows, cfg, note):
    joints = list(dict.fromkeys(r["joint"] for r in rows))
    loads = sorted({r["payload_kg"] for r in rows})
    modes = cfg["modes"]
    fig, axes = plt.subplots(1, len(modes), squeeze=False, figsize=(5 * len(modes) + 2, 9), sharey=True)
    fig.subplots_adjust(left=0.21 if len(modes) == 1 else 0.14, right=0.86, top=0.88, bottom=0.12)
    labels = [j.replace("front_", "F").replace("rear_", "R").replace("right_", "R ")
              .replace("left_", "L ").replace("_joint", "").replace("_", " ") for j in joints]
    for mode, ax in zip(modes, axes[0]):
        matrix = np.zeros((len(joints), len(loads)))
        for r in rows:
            if r["mode"] == mode:
                i, k = joints.index(r["joint"]), loads.index(r["payload_kg"])
                matrix[i, k] = max(matrix[i, k], 100 * r["peak_utilization"])
        img = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=100)
        ax.set_xticks(range(len(loads)), [f"{x:g}" for x in loads])
        ax.set_yticks(range(len(joints)), labels, fontsize=9)
        ax.set(xlabel="Payload (kg)", title=LABELS[mode])
    fig.colorbar(img, cax=fig.add_axes([0.89, 0.2, 0.018, 0.61]), label="Peak applied torque / limit (%)")
    finish(fig, path / "torque_heatmap.png", "Peak joint utilization", note + "   /   Includes failed trials", False)


def trace_plots(path, root, cfg, cmd, note, joint):
    kg, seed = max(cfg["payloads"]), cfg["seeds"][0]
    title = joint.removesuffix("_joint").replace("_", " ").title()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.16)
    prefix = "cmd{}_{}_{}_kg{}_".format(*cmd, kg)
    for mode in cfg["modes"]:
        file = root / "trajectories" / f"{prefix}{mode}_seed{seed}_env0.npz"
        with np.load(file) as d:
            j = d["joint_names"].tolist().index(joint)
            t = d["physics_s"]
            axes[0].plot(t, d["q"][:, j], color=COLORS[mode], label=LABELS[mode], lw=1.3)
            axes[1].plot(t, (d["target"] - d["q"])[:, j], color=COLORS[mode], lw=1.2)
    for ax, label in zip(axes, ["Position (rad)", "Target − position (rad)"]):
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[1].set_xlabel("Time (s)")
    detail = f"{note}   /   {kg:g} kg   /   Seed {seed}, world 0"
    finish(fig, path / "ankle_pitch_analysis.png", title, detail)

    mode = "residual" if "residual" in cfg["modes"] else "nominal"
    with np.load(root / "trajectories" / f"{prefix}{mode}_seed{seed}_env0.npz") as d:
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 6))
        fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.16)
        for ax, fields in zip(axes, [("pd", "residual"), ("requested", "applied")]):
            for field, color in zip(fields, COLORS.values()):
                ax.plot(d["physics_s"], d[field][:, j], color=color, lw=1.2,
                        label=field.upper() if field == "pd" else field.title())
            ax.grid(alpha=0.2)
            ax.set_ylabel("Torque (N m)")
            ax.legend(ncol=2, loc="upper right", framealpha=0.9)
        for sign in [-1, 1]:
            axes[1].axhline(sign * d["limits"][j], color=INK, ls=":", lw=1)
        axes[1].set_xlabel("Time (s)")
        finish(fig, path / "torque_decomposition.png", f"{title}   /   {LABELS[mode]}", detail, False)


def plot(root):
    cfg = yaml.safe_load((root / "config.yaml").read_text())
    summary = read_csv(root / "summary.csv")
    joints = read_csv(root / "joint_metrics.csv")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a3b4c3", "axes.labelcolor": INK, "text.color": INK})
    for cmd in cfg["commands"]:
        path = root / "figures"
        if len(cfg["commands"]) > 1:
            path /= "cmd{}_{}_{}".format(*cmd)
        path.mkdir(parents=True, exist_ok=True)

        def matching(rows):
            return [r for r in rows if [r["vx"], r["vy"], r["yaw"]] == cmd]

        ground = "Local plane" if cfg["local_plane"] else "Task plane"
        note = f"{ground}   /   v = ({cmd[0]:g}, {cmd[1]:g}) m/s   /   yaw = {cmd[2]:g} rad/s   /   {cfg['duration']:g} s"
        lines(path, matching(summary), cfg, note)
        heatmap(path, matching(joints), cfg, note)
        if cfg["traces"]:
            trace_plots(path, root, cfg, cmd, note, "front_right_ankle_pitch_joint")
        print(f"Figures saved to {path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    plot(parser.parse_args().results)
