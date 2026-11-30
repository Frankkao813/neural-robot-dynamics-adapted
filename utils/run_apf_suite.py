"""Run a reproducible scenario suite using the existing APF trial entry point."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml


def prepare_scenarios(manifest_path):
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    base = yaml.safe_load((manifest_path.parent / manifest["base_config"]).read_text(encoding="utf-8"))
    from utils.apf_navigation import NavigationConfig
    config = NavigationConfig(**base["navigation"])
    prepared = []
    seen = set()
    for entry in manifest["scenarios"]:
        scenario_id = entry["id"]
        if scenario_id in seen or Path(scenario_id).name != scenario_id or not scenario_id:
            raise ValueError("Scenario IDs must be unique directory names")
        seen.add(scenario_id)
        settings = deepcopy(base)
        scenario = {}
        for robot in ("anymal", "unicycle"):
            start = np.asarray(entry[robot + "_start"], dtype=float)
            goal = np.asarray(entry[robot + "_goal"], dtype=float)
            if start.shape != (2,) or goal.shape != (2,) or not np.isfinite([start, goal]).all():
                raise ValueError("Starts and goals must be finite (X,Z) pairs")
            delta = goal - start
            if np.linalg.norm(delta) <= config.goal_tolerance:
                raise ValueError("Each robot must have a distinct goal outside its starting tolerance")
            scenario[robot + "_pose"] = [*map(float, start), math.atan2(delta[1], delta[0])]
            scenario[robot + "_goal"] = list(map(float, goal))
        separation = np.linalg.norm(np.array(scenario["anymal_pose"][:2]) - scenario["unicycle_pose"][:2])
        if separation <= sum(config.radii) + config.safety_margin:
            raise ValueError("Scenario starts must be outside the configured safety margin")
        settings["scenario"] = scenario
        prepared.append((entry, settings))
    if not prepared:
        raise ValueError("At least one scenario is required")
    return prepared


def save_summary(output, summaries):
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


def plot_suite(output, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    columns = min(5, len(summaries))
    fig, axes = plt.subplots(math.ceil(len(summaries) / columns), columns,
                             figsize=(4.4 * columns, 4.4 * math.ceil(len(summaries) / columns)), squeeze=False)
    for ax, result in zip(axes.flat, summaries):
        with (output / result["id"] / "apf.csv").open() as source:
            rows = list(csv.DictReader(source))
        for robot, color in (("anymal", "#1768AC"), ("unicycle", "#D86B16")):
            positions = np.array([[float(row[robot + "_x"]), float(row[robot + "_z"])] for row in rows])
            goal = [result[robot + "_goal_x"], result[robot + "_goal_z"]]
            ax.plot(*positions.T, color=color, lw=2)
            ax.scatter(*positions[0], marker="o", s=45, color=color, zorder=5)
            ax.scatter(*positions[-1], marker="s", s=45, color=color, zorder=5)
            ax.scatter(*goal, marker="*", s=100, edgecolor=color, facecolor="white", zorder=4)
            ax.add_patch(Circle(goal, result["goal_tolerance_m"], fill=False,
                                edgecolor=color, linestyle=":", alpha=0.6))
        status = "SUCCESS" if result["success"] else result["termination"].upper()
        ax.set_title(f"{result['id'][:2]}. {result['name']}\n{status} | {result['end_time_s']:.2f} s", fontsize=10)
        ax.set(xlabel="X (m)", ylabel="Z (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(summaries):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=c, lw=2, label=n) for c, n in [("#1768AC", "ANYmal"), ("#D86B16", "Unicycle")]]
    handles += [Line2D([], [], color="#444444", marker=m, linestyle="None", label=n)
                for m, n in [("o", "Start"), ("s", "Recorded end"), ("*", "Final goal")]]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Ten APF scenarios | ANYmal limit ±15° | unchanged policy and gains", fontsize=16)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(output / "scenario_trajectories.png", dpi=180)
    fig.savefig(output / "scenario_trajectories.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, default=ROOT / "configs/apf_ten_scenarios.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    prepared = prepare_scenarios(args.scenarios)
    if args.validate_only:
        print(f"Validated {len(prepared)} scenarios; headings face goals; no initial safety-margin violations.")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "scenario_manifest.yaml").write_text(args.scenarios.read_text(encoding="utf-8"), encoding="utf-8")
    from utils.run_apf import main as run_trial
    summaries = []
    for entry, settings in prepared:
        scenario_id = entry["id"]
        config_path = args.output / (scenario_id + ".yaml")
        config_path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        trial_dir = args.output / scenario_id
        print(f"START {scenario_id}: {entry['name']}", flush=True)
        wall_start = time.monotonic()
        with (args.output / (scenario_id + ".log")).open("w", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                run_trial(["--config", str(config_path), "--output", str(trial_dir), "--device", args.device])
        metadata = json.loads((trial_dir / "apf.json").read_text())
        with (trial_dir / "apf.csv").open() as source:
            rows = list(csv.DictReader(source))
        result = dict(id=scenario_id, name=entry["name"], success=metadata["termination"] == "goals_reached",
                      termination=metadata["termination"], end_time_s=metadata["time"],
                      completion_time_s=metadata["time"] if metadata["termination"] == "goals_reached" else None,
                      anymal_arrival_s=metadata["reached_times"][0], unicycle_arrival_s=metadata["reached_times"][1],
                      minimum_surface_clearance_m=metadata["minimum_surface_clearance"],
                      margin_violated=any(float(r["safety_clearance"]) < 0 for r in rows),
                      fall=any(int(r["fall"]) for r in rows), footprint_overlap=any(int(r["footprint_overlap"]) for r in rows),
                      seed=metadata["seed"], heading_limit_deg=metadata["navigation"]["heading_limit_degrees"],
                      goal_tolerance_m=metadata["navigation"]["goal_tolerance"],
                      timeout_s=metadata["navigation"]["timeout"], wall_runtime_s=time.monotonic() - wall_start)
        for robot in ("anymal", "unicycle"):
            pose = settings["scenario"][robot + "_pose"]
            goal = settings["scenario"][robot + "_goal"]
            for axis, j in (("x", 0), ("z", 1)):
                result[robot + "_start_" + axis] = pose[j]
                result[robot + "_goal_" + axis] = goal[j]
                result[robot + "_actual_end_" + axis] = float(rows[-1][robot + "_" + axis])
                if not math.isclose(float(rows[0][robot + "_" + axis]), pose[j], abs_tol=1e-5):
                    raise RuntimeError("Recorded start differs from the requested scenario")
            actual_heading = float(rows[0][robot + "_heading"])
            delta = actual_heading - pose[2]
            if abs(math.atan2(math.sin(delta), math.cos(delta))) > 1e-5:
                raise RuntimeError("Recorded heading differs from the requested scenario")
            result[robot + "_initial_heading_deg"] = math.degrees(pose[2])
            result[robot + "_final_goal_distance_m"] = float(rows[-1][robot + "_goal_distance"])
        summaries.append(result)
        save_summary(args.output, summaries)
        print(f"DONE {scenario_id}: {result['termination']} at {result['end_time_s']:.3f}s; "
              f"min clearance={result['minimum_surface_clearance_m']:.3f}m", flush=True)
    plot_suite(args.output, summaries)
    print(f"Finished: {sum(r['success'] for r in summaries)}/{len(summaries)} successes. Results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
