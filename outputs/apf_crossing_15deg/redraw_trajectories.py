"""Redraw the recorded 15-degree trial with explicit start/end/goal labels."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

folder = Path(__file__).resolve().parent
metadata = json.loads((folder / "apf.json").read_text())
with (folder / "apf.csv").open() as source:
    rows = list(csv.DictReader(source))
times = np.array([float(r["time"]) for r in rows])
colors = {"anymal": "#1768AC", "unicycle": "#D86B16"}
names = {"anymal": "ANYmal", "unicycle": "Unicycle"}
label_positions = {
    "anymal": {"start": (-0.65, 0.85), "end": (6.0, -1.0), "goal": (7.0, 1.05)},
    "unicycle": {"start": (4.35, -2.8), "end": (5.15, 3.45), "goal": (1.0, 4.55)},
}

plt.rcParams.update({"font.size": 11, "axes.titlesize": 16, "axes.labelsize": 12})
fig, ax = plt.subplots(figsize=(10.5, 8.8))
fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.17)
fig.suptitle("APF crossing experiment: ANYmal waypoint limit ±15°", y=0.965, fontsize=17, weight="bold")
fig.text(0.5, 0.925, "Recorded simulation trajectories • both goals reached at 10.53 s", ha="center", color="#444444")

def label(text, point, text_position, color):
    ax.annotate(text, xy=point, xytext=text_position, textcoords="data", color=color,
                fontsize=11, va="center", ha="left", linespacing=1.5,
                arrowprops=dict(arrowstyle="-", color=color, lw=1.1),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.94),
                zorder=8)

for i, robot in enumerate(("anymal", "unicycle")):
    name, color = names[robot], colors[robot]
    positions = np.array([[float(r[robot + "_x"]), float(r[robot + "_z"])] for r in rows])
    start, end = positions[0], positions[-1]
    goal = metadata["scenario"][robot + "_goal"]
    ax.plot(*positions.T, color=color, lw=2.8, zorder=3)
    ax.scatter(*start, marker="o", s=125, color=color, edgecolor="white", linewidth=1.5, zorder=6)
    ax.scatter(*end, marker="s", s=130, color=color, edgecolor="white", linewidth=1.5, zorder=6)
    ax.scatter(*goal, marker="*", s=260, facecolor="white", edgecolor=color, linewidth=1.6, zorder=5)
    ax.add_patch(Circle(goal, metadata["navigation"]["goal_tolerance"], fill=False,
                        linestyle="--", edgecolor=color, linewidth=1.3, alpha=0.65, zorder=2))
    label(f"{name} START\n({start[0]:.2f}, {start[1]:.2f}) m · t = 0 s", start,
          label_positions[robot]["start"], color)
    arrival = metadata["reached_times"][i]
    end_note = f"goal entered at {arrival:.2f} s" if robot == "anymal" else f"stopped at {arrival:.2f} s"
    label(f"{name} END\n({end[0]:.2f}, {end[1]:.2f}) m\n{end_note}", end,
          label_positions[robot]["end"], color)
    label(f"{name} goal\n({goal[0]:.1f}, {goal[1]:.1f}) m", goal,
          label_positions[robot]["goal"], color)
    for t in ([1.0, 5.5, 8.2] if robot == "anymal" else [0.7, 4.9, 6.8]):
        j = int(np.argmin(abs(times - t)))
        k = min(j + 22, len(times) - 1)
        ax.annotate("", xy=positions[k], xytext=positions[j],
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=17), zorder=4)

ax.set(xlabel="World X (m)", ylabel="World Z (m)", xlim=(-1.0, 9.0), ylim=(-3.8, 5.1))
ax.set_aspect("equal", adjustable="box")
ax.set_xticks(np.arange(0, 10, 1))
ax.set_yticks(np.arange(-3, 6, 1))
ax.grid(color="#DDE2E6", linewidth=0.7, alpha=0.8)
ax.set_axisbelow(True)
for spine in ax.spines.values():
    spine.set_color("#AAB3BB")
handles = [Line2D([], [], color=colors[r], lw=2.8, label=names[r]) for r in names]
handles += [Line2D([], [], marker=m, linestyle="None", color="#444444", markersize=s,
                   markerfacecolor="white" if m == "*" else "#444444", label=label_text)
            for m, s, label_text in [("o", 8, "Start"), ("s", 8, "End"), ("*", 13, "Final goal")]]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.085), ncol=5, frameon=False)
fig.text(0.5, 0.055, "Dashed circles: 0.50 m goal tolerance. Arrows: direction of travel. Equal spatial scale.",
         ha="center", color="#555555", fontsize=10)
fig.text(0.5, 0.032, "The unicycle remains stopped from 8.27 s until the trial ends at 10.53 s.",
         ha="center", color="#555555", fontsize=10)
fig.savefig(folder / "trajectories_labeled.png", dpi=200, facecolor="white")
fig.savefig(folder / "trajectories_labeled.svg", facecolor="white")
print(folder / "trajectories_labeled.png")
