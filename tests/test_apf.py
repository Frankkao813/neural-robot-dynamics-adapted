"""APF edge cases and integration with the real walking checkpoint (CPU)."""

from dataclasses import replace
import math
import unittest

import numpy as np

from utils.apf_navigation import (HeadingHold, NavigationConfig, anymal_command, apf_vectors,
                                  body_heading, body_tilt, interval_frames, unicycle_command, wrap)


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = NavigationConfig()

    def test_heading_uses_local_x_with_anymal_import_rotation(self):
        # Y yaw -90 deg composed with ANYmal's X rotation -90 deg.
        self.assertAlmostEqual(body_heading([0, 0, 0, -0.5, -0.5, -0.5, 0.5]), math.pi / 2)
        self.assertAlmostEqual(body_heading([0, 0, 0, 0, -math.sqrt(0.5), 0, math.sqrt(0.5)]), math.pi / 2)

    def test_repulsion_is_surface_based_symmetric_capped_and_inactive_far_away(self):
        c = self.cfg
        goals = [[1, 0], [-1, 0]]
        _, _, rep, _ = apf_vectors([[0, 0], [sum(c.radii) + c.activation_clearance, 0]], goals, c)
        np.testing.assert_allclose(rep, 0, atol=1e-12)
        _, _, rep, _ = apf_vectors([[0, 0], [0.86, 0]], goals, c)
        np.testing.assert_allclose(rep, [[-c.repulsion_cap, 0], [c.repulsion_cap, 0]])
        field, att, rep, coincident = apf_vectors([[0, 0], [0, 0]], goals, c)
        self.assertTrue(coincident)
        self.assertTrue(np.isfinite(field).all())
        np.testing.assert_allclose(rep, 0)
        field, att, rep, _ = apf_vectors([[0, 0], [1, 0]], goals, c, repel=False)
        np.testing.assert_allclose(field, att)
        np.testing.assert_allclose(rep, 0)

    def test_heading_wrap_clip_and_constant_offset_follow_actual_heading(self):
        c = self.cfg
        heading, desired = math.radians(179), math.radians(-170)
        command = anymal_command([3, 4], heading, [math.cos(desired), math.sin(desired)], c)
        self.assertAlmostEqual(math.degrees(command["requested"]), 11)
        self.assertAlmostEqual(math.degrees(command["clipped"]), 10)
        self.assertAlmostEqual(np.linalg.norm(command["waypoint"] - [3, 4]), c.lookahead)
        for heading in (-2.0, 0.4, 3.0):
            command = anymal_command([0, 0], heading, [100, -100], replace(c, offset_degrees=-10), "constant-offset")
            self.assertAlmostEqual(wrap(command["commanded"] - heading), math.radians(-10))

    def test_zero_vector_fallback_and_unicycle_limits(self):
        a = anymal_command([0, 0], 0.7, [0, 0], self.cfg)
        self.assertTrue(a["zero"])
        self.assertAlmostEqual(a["commanded"], 0.7)
        u = unicycle_command(0, [-10, 1], self.cfg)
        self.assertEqual(u["v"], 0)
        self.assertEqual(u["omega"], self.cfg.max_turn_rate)
        self.assertEqual(unicycle_command(1, [0, 0], self.cfg)["omega"], 0)
        self.assertEqual(unicycle_command(0, [1, 0], self.cfg, reached=True)["v"], 0)

    def test_fixed_navigation_clock_and_validation(self):
        self.assertEqual(interval_frames(0.1, 1 / 60, 3), 6)
        for period, repeat in ((0.11, 1), (0.1, 4), (0.001, 1)):
            with self.assertRaises(ValueError):
                interval_frames(period, 1 / 60, repeat)
        for kwargs in ({"interval": 0}, {"radii": (0, 1)}, {"attraction": (-1, 1)},
                       {"safety_margin": 2}, {"lookahead": float("nan")}, {"offset_degrees": 11}):
            with self.assertRaises(ValueError):
                NavigationConfig(**kwargs)


class PolicyIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from utils.run_apf import APFSimulation
        from utils.run_two_robots import DEFAULT_CONFIG, DEFAULT_POLICY, load_anymal_config
        cls.factory, cls.config_path, cls.checkpoint, cls.load = APFSimulation, DEFAULT_CONFIG, DEFAULT_POLICY, staticmethod(load_anymal_config)

    def make_sim(self, navigation=None, mode="apf", alone=False, overlap=False):
        cfg = self.load(self.config_path, self.checkpoint, 0)
        cfg["env"]["control_steps"] = 3
        cfg["env"]["warp_env_cfg"].update(startup_heading_hold_seconds=0.05,
                                             startup_heading_ramp_seconds=0.1)
        scenario = dict(anymal_pose=[0, 0, 0], anymal_goal=[8, 0],
                        unicycle_pose=[0, 0, 0] if overlap else [3.6, -3, math.pi / 2],
                        unicycle_goal=[3.6, 4])
        return self.factory(cfg, self.checkpoint, navigation or NavigationConfig(timeout=0.25),
                            scenario, mode=mode, alone=alone)

    def test_real_policy_snapshot_order_clock_ramp_and_monitor_between_updates(self):
        from unittest.mock import patch
        sim = self.make_sim(mode="constant-offset", alone=True)
        env = sim.anymal.env
        try:
            original = sim.anymal.compute_observations
            observed_targets = []
            def observe(*args):
                self.assertTrue(env.moving_waypoint)
                np.testing.assert_allclose(env.waypoints[0, [0, 2]], sim.a_command["waypoint"], atol=1e-6)
                observed_targets.append(env.waypoints.copy())
                return original(*args)
            with patch.object(sim.anymal, "compute_observations", side_effect=observe):
                while not sim.step():
                    pass
            self.assertEqual(sim.reason, "timeout")
            self.assertEqual(len(sim.rows), sim.frame + 1)
            np.testing.assert_allclose([r["time"] for r in sim.rows], np.arange(sim.frame + 1) / 60)
            updates = [r for r in sim.rows if r["nav_update"]]
            np.testing.assert_allclose([r["time"] for r in updates], [0, 0.1, 0.2])
            for r in updates:
                self.assertAlmostEqual(wrap(r["anymal_command_heading"] - r["anymal_heading"]), math.radians(10))
                self.assertEqual(r["anymal_apf_x"], 0)
            self.assertAlmostEqual(env.waypoint_start_times[0], 0)
            self.assertEqual(sim.rows[0]["anymal_policy_reference"], 0)
            self.assertGreater(abs(sim.rows[12]["anymal_policy_reference"]), 0.05)
            self.assertFalse(env.completed_waypoint_route[0])
            self.assertAlmostEqual(sim.elapsed, sim.anymal.env.sim_time)
            self.assertAlmostEqual(sim.elapsed, sim.unicycle.sim_time)
            self.assertGreater(len(observed_targets), len(updates))
            # Even a target inside static-route tolerance must not complete.
            env.set_moving_waypoint(sim.snapshot["positions"][0])
            original(sim.obs, sim.episode_step, sim.horizon)
            self.assertFalse(env.completed_waypoint_route[0])
        finally:
            sim.close()

    def test_initial_overlap_ends_without_commands_or_advancing(self):
        sim = self.make_sim(overlap=True)
        try:
            self.assertTrue(sim.step())
            self.assertEqual(sim.reason, "footprint_overlap")
            self.assertEqual(sim.frame, 0)
            self.assertIsNone(sim.a_command)
            self.assertEqual(sim.rows[0]["coincident_centers"], 1)
            self.assertEqual(sim.rows[0]["simulator_robot_contact"], "not_modeled")
        finally:
            sim.close()

    def test_fixed_heading_reaches_policy_despite_translation_and_navigation_updates(self):
        sim = self.make_sim(NavigationConfig(timeout=0.4), mode="fixed-offset", alone=True)
        try:
            while not sim.step():
                pass
            rows = [r for r in sim.rows if r["policy_update"] and r["time"] >= 0.15]
            self.assertGreater(len(rows), 2)
            for r in rows:
                self.assertAlmostEqual(r["anymal_policy_reference"], math.radians(10), places=6)
                self.assertEqual(r["anymal_heading_accept_count"], 1)
            self.assertGreater(np.linalg.norm(sim.snapshot["positions"][0]), 0.001)
            self.assertTrue(np.isfinite(sim.rows[-1]["anymal_yaw_rate"]))
            # Explicit heading override can be cleared, and reset cannot retain it.
            env = sim.anymal.env
            env.set_moving_waypoint(sim.snapshot["positions"][0] + [0, 2])
            sim.anymal.compute_observations(sim.obs, sim.episode_step, sim.horizon)
            self.assertAlmostEqual(float(env.heading_yaws[0]), -math.pi / 2, places=5)
            env.set_moving_waypoint([2, 2], heading_yaw=0.2)
            sim.anymal.reset()
            self.assertIsNone(env.moving_heading_yaw)
        finally:
            sim.close()

    def test_hold_timeout_is_monitored_between_policy_updates(self):
        from unittest.mock import patch
        cfg = NavigationConfig(heading_hold=True, heading_settle_seconds=0.02,
                               heading_timeout_seconds=0.11, timeout=1)
        sim = self.make_sim(cfg, mode="constant-offset", alone=True)
        original = sim.read_snapshot
        def unsettled():
            snapshot = original()
            snapshot["yaw_rate"] = 1.0
            return snapshot
        try:
            with patch.object(sim, "read_snapshot", side_effect=unsettled):
                while not sim.step():
                    pass
            self.assertEqual(sim.reason, "heading_settle_timeout")
            self.assertAlmostEqual(sim.elapsed, 16 / 60)
            self.assertEqual(sim.rows[-1]["anymal_heading_accept_count"], 1)
        finally:
            sim.close()

    def test_collision_monitor_interrupts_repeated_action_between_navigation_updates(self):
        from unittest.mock import patch
        sim = self.make_sim()
        original = sim.read_snapshot
        def approaching():
            snapshot = original()
            if sim.frame == 2:
                positions = snapshot["positions"].copy()
                positions[1] = positions[0] + [0.1, 0]
                snapshot["positions"] = positions
            return snapshot
        try:
            with patch.object(sim, "read_snapshot", side_effect=approaching):
                self.assertTrue(sim.step())
            self.assertEqual(sim.frame, 2)
            self.assertEqual(sim.reason, "footprint_overlap")
            self.assertEqual(len(sim.rows), 3)
        finally:
            sim.close()


class HeadingHoldTests(unittest.TestCase):
    def setUp(self):
        self.cfg = NavigationConfig(heading_hold=True, heading_settle_seconds=0.2,
                                    heading_timeout_seconds=1.0)

    def test_wrap_dwell_yaw_rate_and_latest_request(self):
        hold = HeadingHold(self.cfg)
        hold.accept(math.radians(179), 0)
        self.assertFalse(hold.accept(0.5, 0.1))
        hold.observe(0.1, math.radians(-179), 0)
        hold.observe(0.2, math.radians(-179), 0.2)  # Passing through is not settled.
        self.assertIsNone(hold.stable_since)
        hold.observe(0.3, math.radians(-179), 0)
        hold.observe(0.49, math.radians(-179), 0)
        self.assertFalse(hold.ready)
        hold.observe(0.5, math.radians(-179), 0)
        self.assertTrue(hold.ready)
        self.assertTrue(hold.accept(-0.7, 0.5))
        self.assertAlmostEqual(hold.target, -0.7)  # No replay of the rejected 0.5 request.
        self.assertEqual(hold.accepted_count, 2)
        self.assertFalse(hold.ready)

    def test_error_excursion_resets_dwell_and_startup_excludes_timeout(self):
        hold = HeadingHold(self.cfg, startup_seconds=1.5)
        hold.accept(0.1, 0)
        hold.observe(1.4, 0.1, 0)
        self.assertIsNone(hold.stable_since)
        self.assertFalse(hold.timed_out)
        hold.observe(1.5, 0.1, 0)
        hold.observe(1.6, 0.3, 0)
        hold.observe(1.7, 0.1, 0)
        self.assertFalse(hold.ready)
        hold.observe(2.5, 0.3, 0)
        self.assertTrue(hold.timed_out)

    def test_tilt_accounts_for_urdf_import_rotation(self):
        self.assertAlmostEqual(body_tilt([0, 0, 0, -math.sqrt(0.5), 0, 0, math.sqrt(0.5)]), 0)
        self.assertAlmostEqual(body_tilt([0, 0, 0, 0, 0, 0, 1]), math.pi / 2)

    def test_invalid_settling_settings(self):
        for kwargs in ({"heading_hold": 1}, {"heading_settle_seconds": 0},
                       {"heading_yaw_rate_degrees": -1}, {"heading_tolerance_degrees": 10},
                       {"heading_timeout_seconds": 0.1}):
            with self.assertRaises(ValueError):
                replace(self.cfg, **kwargs)


if __name__ == "__main__":
    unittest.main()
