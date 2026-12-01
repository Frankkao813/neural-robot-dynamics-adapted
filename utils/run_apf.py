"""Online APF trials using the existing ANYmal checkpoint and shared clock."""

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import warp as wp
import yaml

from utils.apf_navigation import (HeadingHold, NavigationConfig, anymal_command, apf_vectors,
                                  body_heading, body_tilt, interval_frames, unicycle_command, wrap)
from utils.run_two_robots import (DEFAULT_CONFIG, DEFAULT_POLICY, TwoRobotSimulation,
                                  load_anymal_config, progress)


class APFSimulation(TwoRobotSimulation):
    """Navigation at policy boundaries, monitoring at every paired frame.

    The inherited independent models have no robot-to-robot physics contact.
    Alone mode parks the unicycle adapter, excludes it from navigation and
    termination, and advances its clock with zero commands.
    """

    def __init__(self, cfg, checkpoint, navigation, scenario, mode="apf", alone=False, device="cpu"):
        self.navigation = navigation
        self.mode, self.unicycle_active = mode, not alone
        self.goals = np.asarray([scenario["anymal_goal"], scenario["unicycle_goal"]], dtype=float)
        anymal_pose = scenario["anymal_pose"]
        unicycle_pose = scenario["unicycle_pose"]
        if self.goals.shape != (2, 2) or len(anymal_pose) != 3 or len(unicycle_pose) != 3:
            raise ValueError("Scenario requires (X,Z,theta) poses and (X,Z) goals")
        if not np.isfinite([*anymal_pose, *unicycle_pose, *self.goals.ravel()]).all():
            raise ValueError("Scenario values must be finite")
        if mode not in ("apf", "no-repulsion", "constant-offset", "fixed-offset"):
            raise ValueError("Unknown navigation mode")
        if mode == "fixed-offset" and not alone:
            raise ValueError("fixed-offset requires alone=True")
        warp_cfg = cfg["env"].setdefault("warp_env_cfg", {})
        if warp_cfg.get("task", "forward") != "forward" or warp_cfg.get("obs_type", "dflex") != "dflex":
            raise ValueError("APF runner requires the forward policy with dflex observations")
        # Final goals belong to this runner, not the static waypoint route.
        warp_cfg.pop("waypoints", None)
        warp_cfg.update(heading_yaws=[-float(anymal_pose[2])], terminate_on_last_waypoint=False)
        super().__init__(cfg, checkpoint, device=device, anymal_position=anymal_pose[:2],
                         unicycle_pose=unicycle_pose, speed=0.0, turn_rate=0.0,
                         stop_on_collision=False, anymal_radius=navigation.radii[0],
                         unicycle_radius=navigation.radii[1])
        try:
            self.navigation_frames = interval_frames(navigation.interval, self.frame_dt, self.control_steps)
            self.timeout_frames = math.ceil(navigation.timeout / self.frame_dt - 1e-9)
            # Trial timeout, not the playback config's training horizon, owns completion.
            self.horizon = math.ceil(self.timeout_frames / self.control_steps) + 1
            self.unicycle.max_speed = navigation.max_speed
            self.unicycle.max_turn_rate = navigation.max_turn_rate
            self.frame = 0
            self.reason = ""
            self.reached = np.zeros(2, dtype=bool)
            self.reached_times = [None, None]
            self.rows = []
            self.command_time = None
            self.a_command = self.u_command = None
            self.fields = self.attraction = self.repulsion = np.zeros((2, 2))
            self.coincident = False
            self.policy_reference = None
            env = self.anymal.env
            self.heading_hold = (HeadingHold(navigation, env.startup_heading_hold_seconds
                                             + env.startup_heading_ramp_seconds)
                                 if navigation.heading_hold or mode == "fixed-offset" else None)
            self.snapshot = self.read_snapshot()
            self.initial_distances = np.linalg.norm(self.goals - self.snapshot["positions"], axis=1)
            self.monitor(check_policy=False)
            self.rows.append(self.record())
        except Exception:
            self.close()
            raise

    def read_snapshot(self):
        # Neither model advances between these reads. eval_fk refreshes ANYmal
        # poses from authoritative generalized coordinates, as in the old runner.
        bodies, uni = self.transforms()
        transforms = np.stack([bodies[0], uni]).copy()
        positions = transforms[:, [0, 2]].copy()
        headings = []
        heading_valid = []
        for transform in transforms:
            try:
                headings.append(body_heading(transform))
                heading_valid.append(True)
            except ValueError:
                headings.append(float("nan"))
                heading_valid.append(False)
        transforms.setflags(write=False)
        positions.setflags(write=False)
        previous = getattr(self, "snapshot", None)
        yaw_rate = float("nan")
        if previous is not None and self.elapsed > previous["time"]:
            yaw_rate = wrap(headings[0] - previous["headings"][0]) / (self.elapsed - previous["time"])
        return dict(time=self.elapsed, transforms=transforms, positions=positions,
                    headings=tuple(headings), heading_valid=tuple(heading_valid),
                    yaw_rate=yaw_rate, tilt=body_tilt(transforms[0]))

    def monitor(self, check_policy=True):
        s, c = self.snapshot, self.navigation
        self.distance = float(np.linalg.norm(s["positions"][0] - s["positions"][1]))
        self.clearance = self.distance - sum(c.radii)
        self.coincident = self.distance <= c.vector_epsilon
        self.goal_distances = np.linalg.norm(self.goals - s["positions"], axis=1)
        for i in range(2):
            if (i == 0 or self.unicycle_active) and self.goal_distances[i] <= c.goal_tolerance:
                if not self.reached[i]:
                    self.reached_times[i] = self.elapsed
                self.reached[i] = True
        policy_termination = False
        if check_policy:
            self.cost.zero_()
            self.done.zero_()
            self.anymal.compute_cost_termination(self.episode_step, self.horizon, self.cost, self.done)
            policy_termination = bool(self.done.numpy()[0])
        # Reuse the existing torso/knee/height termination, plus undefined
        # projected heading. No invented orientation or stopping controller.
        self.fall = (policy_termination or s["transforms"][0, 1] < 0.4
                     or not s["heading_valid"][0])
        self.overlap = self.unicycle_active and self.clearance <= 0.0
        hold = self.heading_hold
        if hold is not None:
            hold.observe(self.elapsed, s["headings"][0], s["yaw_rate"])
        if not np.isfinite(s["transforms"]).all():
            self.reason = "nonfinite_state"
        elif self.overlap:
            self.reason = "footprint_overlap"
        elif self.fall:
            self.reason = "fall"
        elif self.mode not in ("constant-offset", "fixed-offset") and self.reached[0] and (self.reached[1] or not self.unicycle_active):
            self.reason = "goals_reached"
        elif hold is not None and hold.timed_out and not (self.mode == "fixed-offset" and hold.settled_once):
            self.reason = "heading_settle_timeout"
        elif self.frame >= self.timeout_frames:
            self.reason = "timeout"

    def navigate(self):
        s, c = self.snapshot, self.navigation
        if self.mode in ("constant-offset", "fixed-offset"):
            # Bypass APF entirely for the steering experiment.
            self.fields, self.attraction, self.repulsion = (np.zeros((2, 2)) for _ in range(3))
            self.coincident = False
        else:
            self.fields, self.attraction, self.repulsion, self.coincident = apf_vectors(
                s["positions"], self.goals, c, repel=self.mode == "apf", other_active=self.unicycle_active)
        # Both command conversions consume exactly the same immutable snapshot.
        self.a_command = anymal_command(s["positions"][0], s["headings"][0], self.fields[0], c, self.mode)
        hold = self.heading_hold
        if hold is not None:
            # Latest APF request is still evaluated; rejected requests are never queued.
            if self.mode != "fixed-offset" or hold.target is None:
                hold.accept(self.a_command["commanded"], s["time"])
            self.a_command["commanded"] = hold.target
            self.a_command["waypoint"] = s["positions"][0] + c.lookahead * np.array(
                [math.cos(hold.target), math.sin(hold.target)])
        self.u_command = unicycle_command(s["headings"][1], self.fields[1], c,
                                          reached=self.reached[1] or not self.unicycle_active)
        self.anymal.env.set_moving_waypoint(
            self.a_command["waypoint"], heading_yaw=None if hold is None else -hold.target)
        self.unicycle.set_commands([[self.u_command["v"], self.u_command["omega"]]])
        self.command_time = s["time"]

    def step(self):
        if self.reason:
            return True
        nav_update = self.frame % self.navigation_frames == 0
        if nav_update:
            self.navigate()
        # Moving waypoint is assigned BEFORE this constructs policy inputs.
        self.anymal.compute_observations(self.obs, self.episode_step, self.horizon)
        self.policy_reference = -float(self.anymal.env.heading_yaws[0])
        with torch.no_grad():
            actions = self.player.get_action(wp.to_torch(self.obs), is_deterministic=True)
        if not torch.isfinite(actions).all():
            raise RuntimeError("ANYmal policy produced non-finite actions")
        self.rows[-1] = self.record(nav_update=nav_update, policy_update=True)
        for _ in range(self.control_steps):
            self.anymal.step(actions)
            self.unicycle.update()
            self.frame += 1
            self.elapsed = self.frame * self.frame_dt
            self.snapshot = self.read_snapshot()
            self.monitor()
            # A supported unicycle stop at goal; ANYmal keeps walking. Arrival
            # is latched, but both robots remain in collision/fall monitoring.
            if self.reached[1] and self.u_command is not None:
                self.u_command.update(v=0.0, omega=0.0)
                self.unicycle.set_commands([[0.0, 0.0]])
            self.rows.append(self.record())
            if self.reason:
                break
        self.episode_step += 1
        return bool(self.reason)

    def record(self, nav_update=False, policy_update=False):
        s, c = self.snapshot, self.navigation
        hold = self.heading_hold
        row = dict(frame=self.frame, time=self.elapsed, mode=self.mode,
                   unicycle_active=int(self.unicycle_active), nav_update=int(nav_update),
                   policy_update=int(policy_update), command_time=self.command_time,
                   center_distance=self.distance, surface_clearance=self.clearance,
                   safety_clearance=self.clearance - c.safety_margin,
                   footprint_overlap=int(self.overlap),
                   simulator_robot_contact="not_modeled", fall=int(self.fall),
                   coincident_centers=int(self.coincident), termination=self.reason,
                   anymal_policy_reference=self.policy_reference,
                   anymal_heading_error=None if self.policy_reference is None else wrap(self.policy_reference - s["headings"][0]),
                   anymal_yaw_rate=s["yaw_rate"], anymal_body_tilt=s["tilt"],
                   anymal_heading_hold=int(hold is not None),
                   anymal_held_heading=None if hold is None else hold.target,
                   anymal_held_error=None if hold is None or hold.target is None else wrap(hold.target - s["headings"][0]),
                   anymal_heading_settled=int(hold is not None and hold.ready),
                   anymal_heading_settled_once=int(hold is not None and hold.settled_once),
                   anymal_heading_accept_count=0 if hold is None else hold.accepted_count,
                   anymal_heading_stable_seconds=0.0 if hold is None or hold.stable_since is None else self.elapsed - hold.stable_since,
                   anymal_heading_hold_seconds=0.0 if hold is None or hold.started_at is None else max(0.0, self.elapsed - hold.started_at))
        for i, prefix in enumerate(("anymal", "unicycle")):
            row.update({prefix + "_" + axis: float(s["transforms"][i, j]) for j, axis in enumerate(("x", "y", "z"))})
            row[prefix + "_heading"] = s["headings"][i]
            row[prefix + "_goal_distance"] = float(self.goal_distances[i])
            row[prefix + "_goal_progress"] = float(self.initial_distances[i] - self.goal_distances[i])
            row[prefix + "_goal_reached"] = int(self.reached[i])
            row[prefix + "_goal_reached_time"] = self.reached_times[i]
            for name, values in (("apf", self.fields), ("attraction", self.attraction), ("repulsion", self.repulsion)):
                for j, axis in enumerate(("x", "z")):
                    row[f"{prefix}_{name}_{axis}"] = float(values[i, j])
        a, u = self.a_command, self.u_command
        row.update(anymal_waypoint_x=None if a is None else float(a["waypoint"][0]),
                   anymal_waypoint_z=None if a is None else float(a["waypoint"][1]),
                   anymal_desired_heading=None if a is None else a["desired"],
                   anymal_command_heading=None if a is None else a["commanded"],
                   anymal_requested_error=None if a is None else a["requested"],
                   anymal_clipped_error=None if a is None else a["clipped"],
                   anymal_zero_vector=None if a is None else int(a["zero"]),
                   unicycle_v=None if u is None else u["v"],
                   unicycle_omega=None if u is None else u["omega"],
                   unicycle_requested_error=None if u is None else u["requested"],
                   unicycle_zero_vector=None if u is None else int(u["zero"]))
        return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/apf_offset_crossing.yaml")
    parser.add_argument("--rl-cfg", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--playback", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=("apf", "no-repulsion", "constant-offset", "fixed-offset"), default="apf")
    hold_options = parser.add_mutually_exclusive_group()
    hold_options.add_argument("--heading-hold", action="store_true", default=None,
                              help="Hold absolute heading until error and yaw rate settle (fixed-offset always holds)")
    hold_options.add_argument("--no-heading-hold", action="store_false", dest="heading_hold")
    parser.add_argument("--heading-tolerance-degrees", type=float)
    parser.add_argument("--heading-yaw-rate-degrees", type=float)
    parser.add_argument("--heading-settle-seconds", type=float)
    parser.add_argument("--heading-timeout-seconds", type=float)
    parser.add_argument("--compare", action="store_true", help="APF and no-repulsion, identical resets and seeds")
    parser.add_argument("--alone", action="store_true", help="Exclude parked unicycle from navigation and outcomes")
    parser.add_argument("--offset-degrees", type=float)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode in ("constant-offset", "fixed-offset") and not args.alone:
        parser.error("Use --alone with offset modes to isolate steering")
    if args.compare and (args.alone or args.mode != "apf"):
        parser.error("--compare requires two robots and --mode apf")
    with args.config.open() as source:
        settings = yaml.safe_load(source)
    options = dict(settings.get("navigation", {}))
    for key in ("offset_degrees", "timeout", "heading_hold", "heading_tolerance_degrees",
                "heading_yaw_rate_degrees", "heading_settle_seconds", "heading_timeout_seconds"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if args.mode == "fixed-offset":
        options["heading_hold"] = True
    navigation = NavigationConfig(**options)
    args.output.mkdir(parents=True, exist_ok=False)
    modes = ("apf", "no-repulsion") if args.compare else (args.mode,)
    for mode in modes:
        seed = int(settings.get("seed", 0))
        np.random.seed(seed)
        torch.manual_seed(seed)
        cfg = load_anymal_config(args.rl_cfg, args.playback, seed)
        cfg["env"].setdefault("warp_env_cfg", {}).update(settings.get("anymal", {}))
        sim = APFSimulation(cfg, args.playback, navigation, settings["scenario"], mode, args.alone, args.device)
        try:
            progress(f"{mode}: navigation={navigation.interval:g}s, policy={sim.control_dt:g}s, shared frame={sim.frame_dt:g}s")
            while not sim.step():
                if sim.frame % 300 == 0:
                    progress(f"{mode}: t={sim.elapsed:.2f}s, clearance={sim.clearance:.3f}m")
            csv_path = args.output / f"{mode}.csv"
            with csv_path.open("x", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=list(sim.rows[0]))
                writer.writeheader()
                writer.writerows(sim.rows)
            summary = dict(mode=mode, termination=sim.reason, time=sim.elapsed,
                           minimum_surface_clearance=min(r["surface_clearance"] for r in sim.rows) if sim.unicycle_active else None,
                           reached_times=sim.reached_times, navigation=asdict(navigation),
                           scenario=settings["scenario"], alone=args.alone, seed=seed,
                           frame_dt=sim.frame_dt, control_dt=sim.control_dt,
                           policy_path=str(args.playback.resolve()), rl_config=cfg,
                           simulator_robot_contact="not_modeled")
            (args.output / f"{mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            progress(f"{mode}: {sim.reason} at {sim.elapsed:.3f}s; saved {csv_path}")
        finally:
            sim.close()
    from utils.plot_apf import plot_trials
    plot_trials([args.output / f"{mode}.csv" for mode in modes], args.output)


if __name__ == "__main__":
    main()
