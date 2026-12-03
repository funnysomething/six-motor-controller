"""Host tests for IMU calibration fits, in-water fits and the calibration dive."""

import math
import unittest

import numpy as np

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.calibration import fit, imu
from raspberry_pi.stabilization.calibration.dive import CalibrationDive
from raspberry_pi.stabilization.control import Stabilizer
from raspberry_pi.stabilization.mathutil import q_from_euler, q_to_R
from raspberry_pi.stabilization.plant import Harness, Plant
from raspberry_pi.stabilization.supervisor import DONE, Health


class ImuFitTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_gyro_bias(self):
        samples = self.rng.normal([0.01, -0.02, 0.003], 0.002, (500, 3))
        bias, noise = imu.fit_gyro_bias(samples)
        self.assertTrue(np.allclose(bias, [0.01, -0.02, 0.003], atol=0.0005))
        with self.assertRaises(ValueError):
            imu.fit_gyro_bias(samples[:10])

    def test_six_face_accelerometer(self):
        bias, scale = np.array([0.02, -0.03, 0.05]), np.array([1.02, 0.98, 1.01])
        faces = []
        for axis in range(3):
            for sign in (1, -1):
                true = np.zeros(3)
                true[axis] = sign
                faces.append(true * scale + bias + self.rng.normal(0, 0.002, (200, 3)))
        fitted_bias, fitted_scale, worst = imu.fit_accel_six_face(faces)
        self.assertTrue(np.allclose(fitted_bias, bias, atol=0.002))
        self.assertTrue(np.allclose(fitted_scale, scale, atol=0.002))
        self.assertLess(worst, 0.01)

    def test_body_rotation_from_level_and_nose_up(self):
        mount = q_to_R(q_from_euler(math.radians(3), math.radians(-90), math.radians(10)))  # body to sensor
        level = mount @ np.array([0, 0, -1.0])
        nose_up = mount @ np.array([1.0, 0, 0])
        R = imu.fit_body_rotation(level, nose_up)
        self.assertTrue(np.allclose(R @ mount, np.eye(3), atol=1e-9))

    def test_magnetometer_ellipsoid(self):
        directions = self.rng.normal(size=(400, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        soft_true = np.array([[1.2, 0.1, 0.0], [0.1, 0.9, 0.05], [0.0, 0.05, 1.05]]) * 40
        raw = directions @ soft_true.T + np.array([12.0, -7.0, 3.0]) + self.rng.normal(0, 0.2, (400, 3))
        hard, soft, residual = imu.fit_mag_ellipsoid(raw)
        self.assertTrue(np.allclose(hard, [12, -7, 3], atol=0.3))
        corrected = (soft @ (raw - hard).T).T
        self.assertLess(np.abs(np.linalg.norm(corrected, axis=1) - 1).max(), 0.03)
        self.assertLess(residual, 0.01)

    def test_thruster_interference_is_removed(self):
        K = self.rng.normal(0, 0.05, (3, 6))
        still = np.array([0.5, 0.0, 0.85])
        commands = self.rng.choice([-100, -60, -30, 0, 30, 60, 100], (300, 6))
        fields = still + (K @ (commands.T / 100)).T + self.rng.normal(0, 0.002, (300, 3))
        fitted = imu.fit_motor_interference(fields, commands, still)
        self.assertTrue(np.allclose(fitted, K, atol=0.002))
        params = P.defaults()["imu"]
        params["mag_soft"] = np.eye(3).tolist()
        params["mag_motor_comp"] = fitted.tolist()
        correction = imu.ImuCorrection(params)
        corrected = correction.mag(fields[0], commands[0])
        self.assertLess(imu.heading_error_deg(corrected, still), 0.5)


class HydroFitTest(unittest.TestCase):
    def test_translation_fit_recovers_mass_and_drag(self):
        m, d_lin, d_quad, b = 5.0, 2.5, 20.0, 0.1
        rng = np.random.default_rng(2)
        windows = []
        for start in (0.0, 20.0):
            t = np.arange(start, start + 4.0, 0.02)
            force = np.where(t - start < 2.0, 0.3, -0.3)
            lagged = fit.lag(t, force, 0.12)
            p, v, pos = 0.0, 0.0, []
            for k in range(len(t)):
                pos.append(p)
                v += (lagged[k] - d_lin * v - d_quad * v * abs(v) + b) / m * 0.02
                p += v * 0.02
            sample = slice(0, None, 15)
            windows.append(dict(t_force=t, force=force, t_pos=t[sample],
                                pos=np.array(pos)[sample] + rng.normal(0, 0.002, len(t[sample]))))
        result = fit.fit_translation_axis(windows, d_quad)
        self.assertAlmostEqual(result["m_eff"], m, delta=0.4)
        self.assertAlmostEqual(result["d_lin"], d_lin, delta=0.8)

    def test_ballast_advice_directions(self):
        ok, lines = fit.ballast_advice(0.2, [0.0, 0.0, -0.02])
        self.assertFalse(ok)
        self.assertIn("Remove", lines[0])
        ok, lines = fit.ballast_advice(1.2, [0.0, 0.0, -0.02])
        self.assertIn("Add", lines[0])
        ok, lines = fit.ballast_advice(0.6, [0.008, 0.0, -0.02])
        self.assertFalse(ok)
        self.assertIn("bow", lines[1])
        ok, lines = fit.ballast_advice(0.6, [0.0, 0.0, -0.02])
        self.assertTrue(ok)

    def test_wall_square_needs_both_edges(self):
        yaws = np.radians(np.arange(-30, 31, 1.0))
        valid = np.abs(yaws - math.radians(2)) < math.radians(9)
        result = fit.wall_square(yaws, valid, spacing_rad=math.radians(1))
        self.assertAlmostEqual(math.degrees(result["heading_zero_rad"]), 2, delta=0.6)
        self.assertAlmostEqual(result["valid_beam_deg"], 9, delta=0.6)
        with self.assertRaises(ValueError):
            fit.wall_square(yaws, np.abs(yaws) < math.radians(40))


class CalibrationDiveTest(unittest.TestCase):
    def test_dive_recovers_plant_parameters(self):
        # Trimmed within what the 50% PWM cap can hold level while descending.
        truth = P.make_params({"hydro": {"net_buoyancy_N": 0.4, "r_cb_m": [0.001, -0.00075, -0.020],
                                         "m_eff": [4.5, 5.5, 6.0], "i_eff": [0.029, 0.070, 0.10]},
                               "sonar": {"valid_beam_deg": 10.0}})
        plant = Plant(truth, position=(-1.0, 0.45, -0.88))
        stab = Stabilizer(P.make_params())
        dive = CalibrationDive(stab)
        harness = Harness(plant, stab)

        class Recorder:
            def imu(self, gyro, accel):
                dive.record_imu(gyro, accel)

        harness.controller = lambda now: dive.step(
            now, Health(sonar_range_m=[v[1] if v else None for v in harness.last_sonar]))
        dive.arm(0.0)
        while dive.mode not in (DONE, "ABORT") and harness.now < 600:
            harness.run(1.0, on_step=Recorder())
        self.assertEqual(dive.mode, DONE, dive.reason)
        hydro = dive.result["params"]["hydro"]
        for got, want in zip(hydro["m_eff"], [4.5, 5.5, 6.0]):
            self.assertAlmostEqual(got, want, delta=0.1 * want)
        self.assertAlmostEqual(hydro["i_eff"][2], 0.10, delta=0.01)
        self.assertAlmostEqual(hydro["net_buoyancy_N"], 0.4, delta=0.05)
        self.assertTrue(np.allclose(hydro["r_cb_m"], [0.001, -0.00075, -0.020], atol=0.001))
        self.assertAlmostEqual(dive.result["params"]["sonar"]["valid_beam_deg"], 10.0, delta=1.0)
        self.assertTrue(dive.result["ballast_ok"])
        self.assertTrue(hydro["verified"])
        reversals = dive.result["params"]["motor"]["measured_reversal_s"]
        self.assertTrue(all(v is not None for v in reversals.values()))


if __name__ == "__main__":
    unittest.main()
