"""Pure planar APF and command conversion; metres, seconds, radians, X-Z."""

from dataclasses import dataclass
import math

import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def body_heading(transform):
    """Project quaternion-rotated local +X onto world X-Z (xyzw quaternion)."""
    qx, qy, qz, qw = transform[3:7]
    x, z = 1 - 2 * (qy * qy + qz * qz), 2 * (qx * qz - qw * qy)
    if math.hypot(x, z) < 1e-8:
        raise ValueError("Body forward axis has no defined ground-plane heading.")
    return math.atan2(z, x)


def body_tilt(transform):
    """Angle between ANYmal local +Z up and world +Y (radians)."""
    qx, qy, qz, qw = transform[3:7]
    return math.acos(float(np.clip(2 * (qy * qz - qw * qx), -1, 1)))


@dataclass(frozen=True)
class NavigationConfig:
    interval: float = 0.1
    attraction: tuple = (1.0, 1.0)
    repulsion: tuple = (1.0, 1.0)
    radii: tuple = (0.60, 0.25)
    safety_margin: float = 0.20
    activation_clearance: float = 2.0
    distance_epsilon: float = 0.05
    vector_epsilon: float = 1e-8
    repulsion_cap: float = 20.0
    lookahead: float = 1.0
    heading_limit_degrees: float = 10.0
    offset_degrees: float = 10.0
    heading_hold: bool = False
    heading_tolerance_degrees: float = 3.0
    heading_yaw_rate_degrees: float = 5.0
    heading_settle_seconds: float = 0.25
    heading_timeout_seconds: float = 5.0
    max_speed: float = 1.0
    max_turn_rate: float = 1.5
    speed_gain: float = 1.0
    turn_gain: float = 2.0
    goal_tolerance: float = 0.5
    timeout: float = 20.0

    def __post_init__(self):
        for name, value in vars(self).items():
            values = value if isinstance(value, (tuple, list)) else (value,)
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"{name} must be finite")
        for name in ("attraction", "repulsion", "radii"):
            if len(getattr(self, name)) != 2:
                raise ValueError(f"{name} must have one value per robot")
        if any(v < 0 for v in (*self.attraction, *self.repulsion, self.safety_margin)):
            raise ValueError("APF gains and margin must be nonnegative")
        for name in ("interval", "distance_epsilon", "vector_epsilon", "repulsion_cap",
                     "lookahead", "max_speed", "max_turn_rate", "speed_gain", "turn_gain",
                     "goal_tolerance", "timeout", "heading_tolerance_degrees",
                     "heading_yaw_rate_degrees", "heading_settle_seconds", "heading_timeout_seconds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if min(self.radii) <= 0 or self.activation_clearance <= self.safety_margin + self.distance_epsilon:
            raise ValueError("Positive radii and activation_clearance > margin + epsilon required")
        if not 0 < self.heading_limit_degrees <= 180 or abs(self.offset_degrees) > self.heading_limit_degrees:
            raise ValueError("Heading limit must be in (0,180], and contain the constant offset")
        if not isinstance(self.heading_hold, bool):
            raise ValueError("heading_hold must be a boolean")
        if self.heading_hold and self.heading_tolerance_degrees >= self.heading_limit_degrees:
            raise ValueError("Heading tolerance must be smaller than the heading step limit")
        if self.heading_timeout_seconds <= self.heading_settle_seconds:
            raise ValueError("Heading timeout must exceed the settling duration")


class HeadingHold:
    """Latch absolute headings; assess uninterrupted settling at every frame."""

    def __init__(self, cfg, startup_seconds=0.0):
        self.cfg = cfg
        self.startup_seconds = startup_seconds
        self.target = None
        self.started_at = None
        self.stable_since = None
        self.ready = False
        self.settled_once = False
        self.timed_out = False
        self.accepted_count = 0

    def accept(self, candidate, time):
        if self.target is not None and not self.ready:
            return False
        self.target = wrap(candidate)
        self.started_at = max(time, self.startup_seconds)
        self.stable_since = None
        self.ready = self.settled_once = self.timed_out = False
        self.accepted_count += 1
        return True

    def observe(self, time, heading, yaw_rate):
        if self.target is None or time < self.started_at:
            return
        stable = (abs(wrap(self.target - heading)) <= math.radians(self.cfg.heading_tolerance_degrees)
                  and math.isfinite(yaw_rate)
                  and abs(yaw_rate) <= math.radians(self.cfg.heading_yaw_rate_degrees))
        if not stable:
            self.stable_since = None
        elif self.stable_since is None:
            self.stable_since = time
        self.ready = (self.stable_since is not None
                      and time - self.stable_since + 1e-9 >= self.cfg.heading_settle_seconds)
        self.settled_once |= self.ready
        self.timed_out = (not self.ready
                          and time - self.started_at + 1e-9 >= self.cfg.heading_timeout_seconds)


def apf_vectors(positions, goals, cfg, repel=True, other_active=True):
    """Linear attraction and capped inverse effective-clearance repulsion.

    c = centre distance - sum(radii), rho = max(c-margin, epsilon).
    F_rep = k_rep * (1/rho - 1/rho0) / rho**2 * away, c < c_on.
    At coincident centres direction is undefined: return zero repulsion and a
    flag. The trial monitor terminates footprint overlap before commanding.
    """
    positions, goals = np.asarray(positions, dtype=float), np.asarray(goals, dtype=float)
    if positions.shape != (2, 2) or goals.shape != (2, 2) or not np.isfinite([positions, goals]).all():
        raise ValueError("Positions and goals must be finite (2,2) arrays")
    attraction = (goals - positions) * np.asarray(cfg.attraction)[:, None]
    repulsion = np.zeros((2, 2))
    delta = positions[0] - positions[1]
    distance = float(np.linalg.norm(delta))
    clearance = distance - sum(cfg.radii)
    coincident = distance <= cfg.vector_epsilon
    if repel and other_active and clearance < cfg.activation_clearance and not coincident:
        rho = max(clearance - cfg.safety_margin, cfg.distance_epsilon)
        rho0 = cfg.activation_clearance - cfg.safety_margin
        magnitude = np.minimum(np.asarray(cfg.repulsion) * (1 / rho - 1 / rho0) / rho**2,
                               cfg.repulsion_cap)
        repulsion[0] = magnitude[0] * delta / distance
        repulsion[1] = -magnitude[1] * delta / distance
    return attraction + repulsion, attraction, repulsion, coincident


def anymal_command(position, heading, vector, cfg, mode="apf"):
    zero = np.linalg.norm(vector) <= cfg.vector_epsilon
    if mode in ("constant-offset", "fixed-offset"):
        requested = math.radians(cfg.offset_degrees)
        desired = wrap(heading + requested)
        zero = False
    else:
        # Keep walking along actual heading; no unsupported stop command.
        desired = heading if zero else math.atan2(vector[1], vector[0])
        requested = wrap(desired - heading)
    limit = math.radians(cfg.heading_limit_degrees)
    clipped = float(np.clip(requested, -limit, limit))
    commanded = wrap(heading + clipped)
    waypoint = np.asarray(position) + cfg.lookahead * np.array([math.cos(commanded), math.sin(commanded)])
    return dict(waypoint=waypoint, desired=desired, commanded=commanded,
                requested=requested, clipped=clipped, zero=bool(zero))


def unicycle_command(heading, vector, cfg, reached=False):
    norm = float(np.linalg.norm(vector))
    zero = norm <= cfg.vector_epsilon
    desired = heading if zero else math.atan2(vector[1], vector[0])
    error = wrap(desired - heading)
    v = min(cfg.max_speed, cfg.speed_gain * norm) * max(0.0, math.cos(error))
    omega = float(np.clip(cfg.turn_gain * error, -cfg.max_turn_rate, cfg.max_turn_rate))
    if zero or reached:
        v, omega = 0.0, 0.0
    return dict(v=v, omega=omega, requested=error, desired=desired, zero=zero)


def interval_frames(interval, frame_dt, control_steps):
    frames = round(interval / frame_dt)
    if frames < 1 or not math.isclose(frames * frame_dt, interval, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError("Navigation interval must be an integer multiple of the shared frame dt")
    if frames % control_steps:
        raise ValueError("Navigation interval must be an integer multiple of policy control dt")
    return frames
