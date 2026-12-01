"""Plot recorded APF simulator trials (never substitute kinematic ANYmal data)."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_trials(paths, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    trials = []
    for path in paths:
        with Path(path).open() as source:
            rows = list(csv.DictReader(source))
        def column(key):
            return np.asarray([float(r[key]) if r[key] else np.nan for r in rows])
        trials.append((Path(path).stem, rows, {k: column(k) for k in rows[0]
                                              if k not in ("mode", "termination", "simulator_robot_contact")}))
    fig, axes = plt.subplots(1, len(trials), figsize=(6 * len(trials), 5), squeeze=False)
    for path, ax, (name, rows, d) in zip(paths, axes[0], trials):
        metadata_path = Path(path).with_suffix(".json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        for robot, color in (("anymal", "tab:blue"), ("unicycle", "tab:orange")):
            if robot == "unicycle" and not d["unicycle_active"][0]:
                continue
            ax.plot(d[robot + "_x"], d[robot + "_z"], color=color, label=robot)
            ax.scatter(d[robot + "_x"][0], d[robot + "_z"][0], color=color, marker="o")
            ax.scatter(d[robot + "_x"][-1], d[robot + "_z"][-1], color=color, marker="x")
            if "scenario" in metadata and name not in ("constant-offset", "fixed-offset"):
                goal = metadata["scenario"][robot + "_goal"]
                ax.scatter(*goal, color=color, marker="*", s=130, label=robot + " final goal")
        ax.set(title=f"{name}: {rows[-1]['termination']}", xlabel="X (m)", ylabel="Z (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "trajectories.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    active = False
    for name, _, d in trials:
        if d["unicycle_active"][0]:
            active = True
            ax.plot(d["time"], d["surface_clearance"], label=name)
    if active:
        margin = trials[0][2]["surface_clearance"][0] - trials[0][2]["safety_clearance"][0]
        ax.axhline(margin, color="orange", linestyle=":", label="safety margin")
        ax.axhline(0, color="red", linestyle="--", label="approximate footprint overlap")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "ANYmal alone: inter-robot clearance is not applicable", ha="center", transform=ax.transAxes)
    ax.set(xlabel="Simulation time (s)", ylabel="Estimated surface clearance (m)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "clearance.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(trials), figsize=(8 * len(trials), 7), squeeze=False)
    for j, (name, _, d) in enumerate(trials):
        t, actual = d["time"], np.unwrap(d["anymal_heading"])
        axes[0, j].plot(t, np.degrees(actual), label="actual body +X")
        for key, label in (("anymal_desired_heading", "APF desired / offset requested"),
                           ("anymal_command_heading", "accepted heading command"),
                           ("anymal_policy_reference", "policy reference (includes startup ramp)")):
            angle = d[key]
            aligned = actual + np.arctan2(np.sin(angle - actual), np.cos(angle - actual))
            axes[0, j].plot(t, np.degrees(aligned), label=label, alpha=0.8)
        mask = d["nav_update"].astype(bool)
        axes[1, j].plot(t[mask], np.degrees(d["anymal_requested_error"][mask]), label="requested error")
        axes[1, j].plot(t[mask], np.degrees(d["anymal_clipped_error"][mask]), label="clipped error")
        if "anymal_heading_error" in d:
            axes[1, j].plot(t, np.degrees(d["anymal_heading_error"]), label="policy reference - actual")
        axes[0, j].set(title=name, ylabel="World heading (degrees)")
        axes[1, j].set(xlabel="Simulation time (s)", ylabel="Heading error (degrees)")
        for ax in axes[:, j]:
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "anymal_heading.png", dpi=160)
    plt.close(fig)

    if all("anymal_yaw_rate" in d for _, _, d in trials):
        fig, axes = plt.subplots(3, len(trials), figsize=(8 * len(trials), 9), squeeze=False)
        for j, (name, _, d) in enumerate(trials):
            t = d["time"]
            axes[0, j].plot(t, np.degrees(d["anymal_held_error"]), label="held heading - actual")
            axes[1, j].plot(t, np.degrees(d["anymal_yaw_rate"]), label="measured heading rate")
            axes[2, j].plot(t, np.degrees(d["anymal_body_tilt"]), label="body up tilt")
            metadata_path = Path(paths[j]).with_suffix(".json")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
            config = metadata.get("navigation", {})
            for index, key in ((0, "heading_tolerance_degrees"), (1, "heading_yaw_rate_degrees")):
                if d["anymal_heading_hold"][0] and key in config:
                    for sign in (-1, 1):
                        axes[index, j].axhline(sign * config[key], color="gray", linestyle=":")
            axes[0, j].set(title=name, ylabel="Held error (degrees)")
            axes[1, j].set(ylabel="Yaw rate (degrees/s)")
            axes[2, j].set(ylabel="Tilt (degrees)", xlabel="Simulation time (s)")
            for ax in axes[:, j]:
                ax.grid(alpha=0.3)
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / "anymal_settling.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot_trials(args.csv, args.output)
