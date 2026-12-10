"""Host tests for the stabilization core: allocation, estimation, control and the run sequence.

Closed-loop tests use the Python plant in raspberry_pi/stabilization/plant.py.
They check signs, data flow and the design targets in simulation. They are not
evidence of pool performance.
"""

import math
import unittest

import numpy as np

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.allocation import (Allocator, ReversalGuard, restoring_wrench,
                                                   thrust_maps, thruster_matrix)
from raspberry_pi.stabilization.control import Stabilizer
from raspberry_pi.stabilization.estimation import (SONAR_DOWN, SONAR_FRONT, AttitudeFilter,
                                                   PositionFilter)
from raspberry_pi.stabilization.mathutil import q_from_euler, q_to_euler
from raspberry_pi.stabilization.plant import Harness, Plant
from raspberry_pi.stabilization.supervisor import ABORT, DONE, HOLD, Health, RunPlan, Supervisor


# Holding position on every axis needs more than the default three running
# thrusters, so the full-hold simulations allow all six.
ALL_SIX = {"control": {"max_active_thrusters": 6}}


def holding(params=None, plant_params=None, **plant_kwargs):
    params = params or P.make_params(ALL_SIX)
    plant = Plant(plant_params or params, **plant_kwargs)
    stab = Stabilizer(params)
    harness = Harness(plant, stab)
    harness.controller = stab.idle
    harness.run(1.0)
    stab.hold_here()
    harness.controller = None
    harness.run(5.0)
    return plant, stab, harness


def track(harness, seconds, fn):
    values = []
    for _ in range(int(seconds * 10)):
        harness.run(0.1)
        values.append(fn())
    return np.array(values)


class AllocationTest(unittest.TestCase):
    def setUp(self):
        self.params = P.make_params({"hydro": {"k_q_Nm_per_N": 0.0}})
        self.B = thruster_matrix(self.params)

    def test_matrix_is_full_rank_and_matches_design_inverse(self):
        self.assertEqual(np.linalg.matrix_rank(self.B), 6)
        inverse = np.linalg.inv(self.B)
        # Rows T1..T6; columns X, Y, Z, K, M, N. Design doc section 3.1 with U = -Z.
        self.assertAlmostEqual(inverse[0, 5], -4.808, places=3)
        self.assertAlmostEqual(inverse[2, 2], -0.25)
        self.assertAlmostEqual(inverse[2, 3], -5.263, places=3)
        self.assertAlmostEqual(inverse[3, 1], 0.342, places=3)
        self.assertAlmostEqual(inverse[4, 2], -0.5)
        self.assertAlmostEqual(inverse[4, 4], -4.0)

    def test_positive_buoyancy_makes_every_vertical_thruster_push_down(self):
        wrench = -restoring_wrench(self.params, q_from_euler(0, 0, 0))
        forces = np.linalg.solve(self.B, wrench)
        self.assertTrue(np.all(forces[2:5] < 0))
        self.assertTrue(np.allclose(forces[[0, 1, 5]], 0))
        self.assertAlmostEqual(forces[4], 2 * forces[2])

    def test_priority_scaling_keeps_limits_and_protects_attitude(self):
        allocator = Allocator(self.B, [-1.0] * 6, [1.0] * 6)
        attitude = np.array([0, 0, 0, 0.05, 0, 0])
        forces, scales = allocator.solve([attitude, np.array([5.0, 0, 0, 0, 0, 0])])
        self.assertEqual(scales[0], 1.0)
        self.assertLess(scales[1], 1.0)
        self.assertTrue(np.all(forces <= 1.0 + 1e-9) and np.all(forces >= -1.0 - 1e-9))
        self.assertTrue(np.allclose((self.B @ forces)[3], 0.05))

    def test_missing_thruster_reallocates_remaining_axes(self):
        allocator = Allocator(self.B, [-2.0] * 6, [2.0] * 6)
        available = np.array([True] * 5 + [False])
        wrench = np.array([0.3, 0, -0.5, 0.01, 0.0, 0.0])
        forces, _ = allocator.solve([wrench], available)
        self.assertEqual(forces[5], 0.0)
        self.assertTrue(np.allclose(self.B @ forces, wrench, atol=1e-9))


class ThrustMapTest(unittest.TestCase):
    def test_round_trip_and_direction(self):
        for m in thrust_maps(P.make_params()):
            low, high = m.limits()
            for force in (low * 0.9, low * 0.2, high * 0.2, high * 0.9):
                self.assertAlmostEqual(m.to_force(m.to_percent(force)), force, places=6)
            self.assertEqual(m.to_percent(0.0), 0.0)

    def test_vertical_push_down_is_forward_spin(self):
        vertical = thrust_maps(P.make_params())[2]
        self.assertGreater(vertical.to_percent(-0.5), 0)
        full = thrust_maps(P.make_params({"motor": {"max_percent": 100.0}}))[2]
        self.assertEqual(full.limits(), (-2.0, 1.6))
        # The default 50% PWM cap leaves about a fifth of full force: thrust grows
        # with the square of PWM above the 8% deadband.
        low, high = vertical.limits()
        self.assertAlmostEqual(low, -0.417, places=3)
        self.assertAlmostEqual(high, 0.333, places=3)
        self.assertEqual(vertical.to_percent(-5.0), 50.0)


class ReversalGuardTest(unittest.TestCase):
    def test_small_opposite_demand_is_blocked_then_large_one_coasts(self):
        guard = ReversalGuard(count=1, reversal_s=0.5, threshold_pct=[30.0], hold_s=0.15)
        self.assertEqual(guard.update(0.0, [50.0]), [50.0])
        self.assertEqual(guard.update(0.02, [-20.0]), [0.0])
        self.assertTrue(guard.available(0.02)[0])
        self.assertEqual(guard.update(0.04, [-60.0]), [0.0])
        self.assertEqual(guard.update(0.20, [-60.0]), [0.0])
        self.assertFalse(guard.available(0.3)[0])
        self.assertEqual(guard.update(0.6, [-60.0]), [0.0])
        self.assertEqual(guard.update(0.71, [-60.0]), [-60.0])

    def test_reversal_is_free_after_motor_rested(self):
        guard = ReversalGuard(count=1, reversal_s=0.5)
        guard.update(0.0, [40.0])
        guard.update(0.1, [0.0])
        self.assertEqual(guard.update(0.7, [-40.0]), [-40.0])


class EstimationTest(unittest.TestCase):
    def test_attitude_converges_to_tilt_and_learns_gyro_bias(self):
        filt = AttitudeFilter()
        q_true = q_from_euler(math.radians(10), math.radians(-5), 0)
        from raspberry_pi.stabilization.mathutil import q_to_R
        accel = q_to_R(q_true).T @ np.array([0, 0, -1.0])
        filt.initialize(np.array([0, 0, -1.0]))
        bias = np.array([0.01, -0.02, 0.0])
        for _ in range(30000):  # 300 s: the bias integrator's time constant is about 50 s
            filt.update(0.01, bias, accel)
        roll, pitch, _ = filt.euler
        self.assertAlmostEqual(math.degrees(roll), 10, delta=0.3)
        self.assertAlmostEqual(math.degrees(pitch), -5, delta=0.3)
        self.assertTrue(np.allclose(filt.bias[:2], bias[:2], atol=0.003))

    def test_compass_gates_reject_distorted_field(self):
        filt = AttitudeFilter()
        filt.initialize(np.array([0, 0, -1.0]))
        north = np.array([0.5, 0, 0.866])
        filt.update_mag(0.0, north)
        filt.capture_mag_offset(north)
        self.assertTrue(filt.update_mag(0.1, north))
        self.assertFalse(filt.update_mag(0.2, north * 1.5))  # magnitude off by 50%
        turned = np.array([0.5 * math.cos(0.6), -0.5 * math.sin(0.6), 0.866])
        self.assertFalse(filt.update_mag(0.3, turned))  # 34 degree jump

    def test_position_filter_rejects_hoop_echo_and_reinitializes_on_persistent_change(self):
        kf = PositionFilter()
        q = q_from_euler(0, 0, 0)
        pos, axis = [0.2, 0.0, 0.0], [1, 0, 0]
        self.assertEqual(kf.update_sonar(SONAR_FRONT, 1.00, q, pos, axis), "init")
        self.assertAlmostEqual(kf.position[0], -1.2)
        kf.predict(0.3, np.zeros(3))
        self.assertEqual(kf.update_sonar(SONAR_FRONT, 0.40, q, pos, axis), "gate")
        self.assertEqual(kf.update_sonar(SONAR_FRONT, 1.01, q, pos, axis), "ok")
        for _ in range(5):
            kf.update_sonar(SONAR_FRONT, 0.40, q, pos, axis)
        self.assertEqual(kf.update_sonar(SONAR_FRONT, 0.40, q, pos, axis), "init")

    def test_tilted_beam_is_not_used(self):
        kf = PositionFilter()
        q = q_from_euler(0, 0, math.radians(20))
        self.assertEqual(kf.update_sonar(SONAR_FRONT, 1.0, q, [0.2, 0, 0], [1, 0, 0]), "beam")


class ClosedLoopTest(unittest.TestCase):
    def test_max_active_caps_the_running_thrusters(self):
        # No cap by default since 2026-12-09; --max-active 3 still caps a run at 3
        stab = Stabilizer(P.make_params({"control": {"max_active_thrusters": 3}}))
        stab.cancel_buoyancy_force = False
        most = 0
        for i in range(200):
            now = i * 0.02
            tilt = math.radians(20) * math.sin(i / 20)
            stab.imu(now, [0.3, -0.2, 0.4], [math.sin(tilt), -math.sin(tilt / 2), -math.cos(tilt)])
            percents, _ = stab.step(now, extra_wrench=[0.5, 0.3, -0.5, 0, 0, 0.1])
            most = max(most, sum(1 for p in percents if p))
        self.assertEqual(most, 3)

    def test_holds_spot_quietly(self):
        plant, stab, harness = holding()
        error = track(harness, 10, lambda: plant.p - stab.target.position)
        self.assertLess(np.abs(error).max(), 0.03)
        tilt = track(harness, 5, lambda: np.degrees(q_to_euler(plant.q)))
        self.assertLess(np.abs(tilt[:, :2]).max(), 1.0)

    def test_rejects_half_newton_push(self):
        plant, stab, harness = holding()
        plant.external_force_w = np.array([0.5, 0.0, 0.0])
        error = np.abs(track(harness, 30, lambda: plant.p - stab.target.position))
        self.assertLess(error[:, 0].max(), 0.12)  # 0.83 N of surge at the 50% cap
        self.assertLess(error[150:, 0].max(), 0.03)  # recovered within 15 s

    def test_rejects_roll_and_yaw_torque(self):
        plant, stab, harness = holding()
        plant.external_torque_b = np.array([0.02, 0.0, 0.01])
        angles = np.abs(track(harness, 15, lambda: np.degrees(q_to_euler(plant.q))))
        self.assertLess(angles[30:, 0].max(), 3.0)
        self.assertLess(angles[50:, 2].max(), 5.0)

    def test_stable_with_wrong_thrust_and_added_mass(self):
        # Full PWM range: at the 50% cap, 30% weaker thrust cannot hold 0.7 N of
        # buoyancy level. The model-error robustness is what this test checks.
        truth = P.make_params({"motor": {"water_scale": [0.7] * 6, "max_percent": 100.0},
                               "hydro": {"m_eff": [5.0, 6.0, 6.5], "net_buoyancy_N": 0.7}})
        plant, stab, harness = holding(plant_params=truth,
                                       params=P.make_params({"motor": {"max_percent": 100.0}, **ALL_SIX}))
        plant.external_force_w = np.array([0.3, -0.3, 0.0])
        error = np.abs(track(harness, 30, lambda: plant.p - stab.target.position))
        self.assertLess(error.max(), 0.20)
        self.assertLess(error[200:].max(), 0.05)

    def test_holds_attitude_and_height_without_sway_thruster(self):
        plant, stab, harness = holding()
        stab.healthy[5] = False
        plant.forces[5] = 0.0
        tilt = track(harness, 10, lambda: np.degrees(q_to_euler(plant.q)))
        self.assertLess(np.abs(tilt[:, :2]).max(), 3.0)
        self.assertLess(abs(plant.p[2] - stab.target.position[2]), 0.05)


class SupervisorTest(unittest.TestCase):
    def run_mission(self, plant, sup, stab, seconds, health=None):
        harness = Harness(plant, stab)

        class Recorder:
            def imu(self, gyro, accel):
                sup.record_imu(gyro, accel)

        def controller(now):
            h = health(now) if health else Health()
            h.sonar_range_m = [v[1] if v else None for v in harness.last_sonar]
            return sup.step(now, h)

        harness.controller = controller
        sup.arm(0.0)
        modes = []
        for _ in range(int(seconds)):
            harness.run(1.0, on_step=Recorder())
            modes.append(sup.mode)
        return modes

    def test_surface_to_hold_and_back_up(self):
        params = P.make_params(ALL_SIX)
        plant = Plant(params, position=(-1.0, 0.45, -0.88), gyro_bias=(0.01, -0.008, 0.005))
        stab = Stabilizer(params)
        sup = Supervisor(stab, RunPlan(hold_height_m=0.40, hold_seconds=20))
        modes = self.run_mission(plant, sup, stab, 65)
        self.assertEqual(modes[2], "START_DELAY")
        self.assertIn(HOLD, modes)
        self.assertTrue(np.allclose(stab.attitude.bias, [0.01, -0.008, 0.005], atol=0.002))
        self.assertEqual(sup.mode, DONE)
        self.assertLess(plant.p[2], -0.80)  # floated back up

    def test_tilt_abort_stops_thrusters(self):
        params = P.make_params()
        plant = Plant(params, position=(-1.0, 0.45, -0.88))
        stab = Stabilizer(params)
        sup = Supervisor(stab, RunPlan(hold_seconds=60))
        def health(now):
            if now > 25:
                plant.external_torque_b = np.array([0.5, 0, 0])
            return Health()

        self.run_mission(plant, sup, stab, 35, health)
        self.assertEqual(sup.mode, ABORT)
        self.assertIn("tilt", sup.reason)
        self.assertEqual(plant.command, [0.0] * 6)

    def test_stale_imu_aborts(self):
        stab = Stabilizer(P.make_params())
        sup = Supervisor(stab)
        sup.arm(0.0)
        sup.step(0.1, Health(imu_age_s=0.2))
        self.assertEqual(sup.mode, ABORT)


class ParamsTest(unittest.TestCase):
    def test_estimates_cannot_arm_and_save_never_overwrites(self):
        import tempfile, pathlib
        params = P.make_params()
        with self.assertRaises(RuntimeError):
            P.require_verified(params)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "vehicle.json"
            P.save(params, path)
            self.assertEqual(P.load(path)["hydro"]["mass_kg"], 3.2)
            with self.assertRaises(FileExistsError):
                P.save(params, path)


if __name__ == "__main__":
    unittest.main()
