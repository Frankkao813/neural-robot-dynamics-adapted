# Minimal online APF prototype

This prototype uses the existing forward-walk ANYmal checkpoint, physical
ground-truth ANYmal dynamics, and the existing ideal velocity unicycle. No
policy training, speed/stop command for ANYmal, passing-side preference,
adaptive activation distance, or yielding rule is introduced. The attached
execution plan was background; its proposed encounter adaptations are outside
this implementation's scope.

## Repository path and conventions

| File | Role |
| --- | --- |
| `utils/run_two_robots.py` | Existing shared runner, `TwoRobotSimulation`, checkpoint loading, `transforms()` with refreshed forward kinematics. Reused without changes. |
| `envs/neural_environment.py` | Observation/action wrapper, ground-truth stepping, action-to-PD path. Unchanged. |
| `envs/warp_sim_envs/env_anymal.py` | Waypoints become negative Y-yaw references; observations rotate torso quaternion/velocities into that reference frame. Adds `set_moving_waypoint()`. |
| `envs/warp_sim_envs/env_anymal_joint_position_control.py` | Existing 12-action joint-position PD controller, action scale 0.5. Unchanged. |
| `envs/warp_sim_envs/env_unicycle.py` | Bounded physical `(v, omega)` commands and exact constant-command integration. Unchanged. |
| `utils/apf_navigation.py` | Config validation, APF vectors, heading extraction, robot command conversion. |
| `utils/run_apf.py` | Focused headless trial runner subclass; shared snapshots, navigation schedule, per-frame monitoring/logging, paired comparison. |
| `configs/apf_offset_crossing.yaml` | Scenario, footprint estimates, gains, timing and command limits. |
| `utils/plot_apf.py` | Trajectory, clearance and heading PNGs from real simulation CSVs. |
| `tests/test_apf.py` | Edge cases and real-checkpoint integration tests. |

Warp is **Y-up**, so positions for navigation are world `(X,Z)` metres. Both
robots' physical forward direction is quaternion-rotated **local +X**. ANYmal's
URDF import rotates -90 degrees about X, mapping its local +Z up axis to world
+Y; this leaves local +X forward. Heading is `atan2(forward_Z, forward_X)`,
positive from world +X toward +Z. Quaternions are `(qx,qy,qz,qw)`.
Internal ANYmal `heading_yaws` use the opposite sign (positive about world +Y).
Actual heading is always extracted from the body quaternion, never from that
command reference. A vertical forward axis has undefined planar heading and
terminates as a fall diagnostic before another command is generated.

The default shared frame is 1/60 s. ANYmal uses 10 Featherstone substeps/frame;
the unicycle advances one exact kinematic frame. Policy actions update every
`control_steps * frame_dt` (default one frame). Navigation defaults to 0.1 s
(six frames). Intervals must be exact integer multiples of policy control dt;
invalid intervals are rejected, not silently rounded. The fixed integer frame
counter prevents navigation timing drift. Timeout is rounded up to a shared
frame, with less than one frame overshoot.

## APF and command equations

For robot i, other robot j, position p, final goal g:

```
d = ||p_i - p_j||                           centre distance, metres
c = d - (r_i + r_j)                         estimated surface clearance
rho = max(c - m, epsilon_d)                  regularized clearance past margin
rho_0 = c_on - m

F_att,i = k_att,i * (g_i - p_i)
F_rep,i = min(F_max, k_rep,i * (1/rho - 1/rho_0) / rho^2)
          * (p_i - p_j)/d                    when c < c_on
F_rep,i = 0                                 otherwise
F_i = F_att,i + F_rep,i
```

These are virtual navigation vectors, not physical forces applied in Warp.
Defaults: `k_att=(1,1)`, `k_rep=(1,1)`, `r=(0.60,0.25)` m, margin `m=0.20` m,
activation **surface clearance** `c_on=2.0` m (centre distance 2.85 m),
`epsilon_d=0.05` m and `F_max=20`. Each robot's two gains are independently
configurable. The distance clamp and cap bound repulsion near the margin or
contact. Radii are approximate circumscribing circles, not validated swept
footprints of moving legs. The unicycle box is 0.4 by 0.25 m (half-diagonal
about 0.236 m); the 0.25 m estimate also covers its nose marker approximately.

At separation at or below `vector_epsilon=1e-8`, the radial direction is
undefined: the APF helper returns finite zero repulsion and a diagnostic flag.
The trial monitor ends on the already-overlapping footprints before generating
commands. No arbitrary lateral direction is invented.

For ANYmal:

```
theta_desired = atan2(F_Z, F_X)
e_requested = atan2(sin(theta_desired-theta_actual),
                    cos(theta_desired-theta_actual))
e_clipped = clip(e_requested, -limit, +limit)
theta_command = theta_actual + e_clipped
waypoint = p_A + lookahead * (cos(theta_command), sin(theta_command))
```

Default `limit=10 degrees`, `lookahead=1.0 m`. This limit applies **at each
navigation update**, relative to actual heading. It is a provisional command
constraint, not a guaranteed body turn angle, angular velocity, or physical
curvature. Between updates the waypoint stays fixed in world coordinates, so
its bearing changes as the robot moves. APF magnitude does not control ANYmal
speed. If `||F|| <= 1e-8`, the waypoint points along actual heading and the
fallback is logged; ANYmal continues using its walking policy.

`set_moving_waypoint()` runs before observation construction. It uses a single
moving steering target that cannot complete the static waypoint route. It
does not reset heading initialization or `waypoint_start_times`. Existing
startup hold/ramp is preserved; the scenario uses 0.5 s hold then a 1 s ramp.
The online ramp wraps the initial-to-requested yaw difference to avoid a
long-way interpolation across +/-pi. Static waypoint playback is unchanged.
The effective policy reference (which includes the ramp and changing waypoint
bearing) is logged separately from the clipped navigation command.

For the unicycle:

```
e_U = wrap(atan2(F_Z,F_X) - theta_U)
v = min(v_max, k_v * ||F_U||) * max(0, cos(e_U))
omega = clip(k_omega * e_U, -omega_max, +omega_max)
```

Defaults: `v_max=1.0 m/s`, `omega_max=1.5 rad/s`, `k_v=1`, `k_omega=2/s`.
There is no reverse motion; forward speed decreases with heading error and
is zero at errors of 90 degrees or more. Zero resultant or final-goal arrival
sets both commands to zero. This is ordinary command conversion and supported
goal stopping, not an encounter yielding rule.

## Snapshot, logging and termination

At each shared boundary, the runner refreshes ANYmal body transforms and copies
both models' positions/quaternions before either robot advances. The immutable
snapshot supplies both actual headings and both command calculations. The
navigation update sets the waypoint and velocities, then constructs the
existing 37-value observation, evaluates the deterministic checkpoint, and
advances both robots. All repeated policy frames still receive monitoring.
This is a logical shared-time snapshot of two independent simulation models.

Each CSV has one row at t=0 and every shared frame, including the final frame.
`nav_update` and `policy_update` identify command boundaries; `command_time`
identifies the snapshot used by held APF vectors and navigation commands.
Rows at update times contain new commands for the following interval.
`anymal_policy_reference` is the reference used by the most recent policy
inference (held over action repeats), not a measurement of body orientation.
CSV fields include both 3D positions, planar headings, final-goal distances,
net goal-distance reduction, first-arrival times, attraction/repulsion/resultant
vectors, waypoint coordinates, requested/clipped ANYmal heading errors,
unicycle heading error and physical commands, centre distance, raw and
margin-adjusted clearance, fallback flags, falls, and termination reason.
JSON records the complete configuration, seed, policy path, timing and outcome.

Trial termination checks run after **every paired frame**, not at the 10 Hz
navigation rate. Priority when simultaneous: invalid state, overlap, fall,
goals, timeout. Initial overlap/low torso/undefined heading is checked before
any command. Definitions:

- **Collision criterion:** estimated circular footprints touch/overlap,
  `c <= 0`. A positive margin violation (`c < 0.20 m`) is recorded separately
  and is not itself collision termination. Discrete monitoring is at shared
  frames, not within ANYmal physics substeps; it is not swept collision detection.
- **Simulator inter-robot contact:** unavailable. Models are independent and
  unicycle shape/ground collision response is disabled. The CSV explicitly
  says `simulator_robot_contact=not_modeled`; overlap is not labeled as measured
  simulator contact. ANYmal's own ground contacts remain physical.
- **Fall:** existing forward-policy termination (torso contact-point depths
  below 0.11 m, knee contact-point depths below 0.07 m, or torso height below
  0.4 m), plus undefined projected heading. This includes the existing
  conservative knee/torso contact rule, not only a fully overturned robot.
- **Goals:** each robot must enter its final-goal radius, default 0.5 m, at
  least once. Arrival is latched and its time logged. The unicycle stops;
  ANYmal continues goal-directed walking because stopping is unsupported.
  Both remain in collision/fall monitoring until trial end. Success means
  both have arrived without a prior failure; it does **not** establish that
  ANYmal can remain parked at its goal. Current distance is always logged.
- **Timeout:** default 20 simulated seconds, independent of playback config's
  training horizon. Neither merely maintaining separation nor timing out
  counts as goal-completion success.

Constant-offset mode bypasses APF entirely and repeatedly sets the waypoint
at actual heading plus a configurable signed offset (default +10 degrees).
Use `--alone`: the unicycle adapter stays parked with zero commands, advances
only its clock, and is excluded from APF, separation termination and goal
completion. It cannot physically interact with ANYmal. Its logged pose is
marked inactive; inter-robot clearance is not applicable. Steering trials end
on fall or timeout, not on the scenario's final goals. Both +/-10-degree trials
use the same startup hold/ramp; steering is not instantaneous during startup.

## Exact commands

PowerShell, using the installed environment on this machine:

```powershell
Set-Location 'C:\Users\USER\Desktop\TAMU\AIRobotics\summer_research\NeuralRobotDynamics-adapted\neural-robot-dynamics'
$apfPython = 'C:\Users\USER\miniconda3\envs\nerd\python.exe'

# Fresh output directory required; paired runs reset both models and RNG seed.
& $apfPython utils/run_apf.py --device cpu --compare --output outputs/apf_crossing_new

& $apfPython utils/run_apf.py --device cpu --mode constant-offset --alone --offset-degrees 10 --timeout 10 --output outputs/apf_plus10_new
& $apfPython utils/run_apf.py --device cpu --mode constant-offset --alone --offset-degrees -10 --timeout 10 --output outputs/apf_minus10_new

# Standalone baseline; same YAML, seed, checkpoint, limits and initial state.
& $apfPython utils/run_apf.py --device cpu --mode no-repulsion --output outputs/apf_baseline_new

# Change scenario, gains, footprint estimates, lookahead or interval in a copy
# of configs/apf_offset_crossing.yaml; select it with --config PATH.
& $apfPython -m unittest tests.test_apf tests.test_two_robots tests.test_unicycle -v

# Regenerate figures without loading a policy or running physics.
& $apfPython utils/plot_apf.py outputs/apf_crossing/apf.csv outputs/apf_crossing/no-repulsion.csv --output outputs/apf_crossing
```

With the project's dependencies already activated, replace `& $apfPython` with
`python`. `--device cuda:0` is available on a suitable CUDA machine but was not
validated here. Runs are headless and automatically produce `trajectories.png`,
`clearance.png`, and `anymal_heading.png`, along with per-mode CSV/JSON files.
The first attempt inside the desktop sandbox failed on Warp kernel-cache
permissions; the successful runs used approved access to the existing cache.

## Recorded CPU results

The default offset crossing starts ANYmal at `(0,0,0)` toward `(8,0)` and the
unicycle at `(3.6,-3,pi/2)` toward `(3.6,4)`. Positions are metres and heading is
radians. Comparison outputs are in `outputs/apf_crossing/`.

| Mode | Outcome | End time | Minimum estimated clearance |
| --- | --- | --- | --- |
| Ordinary APF | Timeout; ANYmal did not reach its goal | 20.000 s | 0.4521 m |
| No repulsion | Both goals reached | 8.9667 s | 0.0378 m |

Initial logged positions/headings match exactly. APF's unicycle arrived at
11.7333 s; ANYmal remained 5.5823 m from its goal at timeout. Neither run
triggered fall or footprint overlap. The no-repulsion trial violated the
0.20 m safety margin. This scenario shows improved clearance but **does not
demonstrate successful APF goal navigation or an advantage in overall success**.
The baseline itself does not collide; it is a close-pass comparison.

The +/-10-degree steering outputs are under `outputs/apf_steering_plus10/` and
`outputs/apf_steering_minus10/`. Both completed the 10 s steering timeout without
a fall. At the fixed 1 m lookahead and 0.1 s navigation interval:

| Offset | Total actual heading change at 10 s | Fitted heading slope, 1.5-10 s |
| --- | --- | --- |
| +10 degrees | +143.710 degrees | +15.994 degrees/s |
| -10 degrees | -65.353 degrees | -7.777 degrees/s |

Slopes are least-squares fits to unwrapped measured heading after the startup
ramp, not guaranteed or instantaneous turn rates. The asymmetry and dependence
on this single setting require further calibration before choosing avoidance
distances. See the CSVs and heading plots for the actual response.

All **29 tests** in `tests.test_apf`, `tests.test_two_robots`, and
`tests.test_unicycle` passed on CPU. These include real-checkpoint stepping,
snapshot/waypoint-before-observation ordering, ramp persistence, zero-vector
and separation handling, angle wrapping/limits, exact navigation scheduling,
per-frame logging, overlap interruption inside a repeated policy action, and
the original ten-second walking regression. Collision interruption testing
injects a colliding snapshot at the second frame; it checks monitoring timing,
not physical contact response. Generated plots were visually inspected.

Unverified: robust avoidance/goal completion across scenarios and seeds;
validated full-body footprint bounds; true robot-to-robot contact response;
CUDA equivalence; a safe lookahead/angle limit across all gait states; and
ANYmal stopping or maintaining a stationary final-goal pose. Ordinary APF can
produce local minima, abrupt direction reversals and infeasible requests.
No encounter adaptation or gain search was added to hide the observed failure.

## Ten-scenario suite

`configs/apf_ten_scenarios.yaml` defines ten start/goal pairs covering an offset
crossing, mirrored crossing, rotated crossing, oblique crossing, direct and
offset head-on encounters, overtaking, parallel travel, converging routes,
and diverging routes. Coordinates are world (X,Z) metres. Each robot starts
pointing directly at its own final goal. Every trial uses seed 0, the same
forward policy, and the existing 15-degree configuration without gain tuning.
These are online APF trials in Warp, not Robotarium trajectory replays.

From the repository directory, with the existing `nerd` environment:

```powershell
& C:/Users/USER/miniconda3/envs/nerd/python.exe utils/run_apf_suite.py --device cpu --output outputs/apf_ten_scenarios_new
```

The output directory must be new. Each trial has its resolved YAML, console
log, per-frame CSV, JSON metadata and plots. `summary.csv` and `summary.json`
record requested starts/goals, actual endpoints, initial headings, success,
termination, both first-arrival times, minimum estimated clearance, safety
margin violation, and simulation end time. `completion_time_s` is populated
only on success; failure/timeout duration is `end_time_s`. `wall_runtime_s`
measures computer execution time and must not be interpreted as robot travel
time. The summary is saved after each completed trial. A combined trajectory
figure labels starts (circles), recorded endpoints (squares), and goals (stars).

Success retains the prototype's first-arrival definition: both robots enter
their 0.5 m goal regions before failure or the 20 s timeout. ANYmal is not
required to remain inside its region after its first arrival; it has no stop
command. A margin violation is recorded separately from footprint overlap.
Ten deterministic configurations are a small diagnostic suite, not a measured
success probability over random encounters or a physical collision guarantee.
