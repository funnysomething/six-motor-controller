"""The IMU bench tool against a fake IMU held by hand: poses off by up to 10 degrees, tremor."""

import math
import unittest

import numpy as np

from raspberry_pi.stabilization import calibrate_imu
from raspberry_pi.stabilization.calibration import imu as fit
from raspberry_pi.stabilization.mathutil import q_from_euler, q_to_R

# Specific force in vehicle axes, in g, for each pose in calibrate_imu.POSES.
POSE_ACCEL = [(0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 1, 0)]


def tilt(rng, degrees):
    """A random rotation of up to `degrees` about a horizontal-ish axis."""
    roll, pitch = rng.uniform(-1, 1, 2) * math.radians(degrees) / math.sqrt(2)
    return q_to_R(q_from_euler(roll, pitch, 0.0))


class HandHeldImu:
    """A fake IMU in a vehicle held by hand.

    Each capture starts with 1 s of handling, then settles into a hold with
    tremor. Poses are off by up to `pose_error_deg`; level holds by up to
    `level_error_deg`.
    """

    def __init__(self, mount, gyro_mount=None, pose_error_deg=10.0, level_error_deg=0.6,
                 tremor_rad_s=0.01, never_steady=False, seed=1):
        self.mount = mount  # vehicle axes = mount @ sensor axes
        self.gyro_mount = mount if gyro_mount is None else gyro_mount
        self.accel_bias = np.array([0.03, -0.02, 0.05])
        self.accel_scale = np.array([1.02, 0.97, 1.01])
        self.gyro_bias = np.radians([0.8, -0.5, 0.3])
        self.rng = np.random.default_rng(seed)
        self.pose_error, self.level_error = pose_error_deg, level_error_deg
        self.tremor = tremor_rad_s
        self.never_steady = never_steady
        self.accel_body = np.array(POSE_ACCEL[0], dtype=float)
        self.handling = 0
        self.turn_samples = 0

    def wait(self, message):
        self.handling = 100
        if message.startswith("Step 2."):
            pose = int(message[7]) - 1
            self.accel_body = tilt(self.rng, self.pose_error) @ np.array(POSE_ACCEL[pose], dtype=float)
        elif message.startswith("Step 3."):
            self.accel_body = tilt(self.rng, self.level_error) @ np.array(POSE_ACCEL[0], dtype=float)
        elif message.startswith("Step 4"):
            self.accel_body = np.array(POSE_ACCEL[0], dtype=float)
            self.handling = 0
            self.turn_samples = 100  # 90 deg nose up over 1 s

    def read_motion(self):
        rate = self.rng.normal(0, self.tremor, 3)
        accel = self.accel_body + self.rng.normal(0, 0.01, 3)
        if self.handling or self.never_steady:
            rate = rate + self.rng.normal(0, 0.3, 3)
            accel = accel + self.rng.normal(0, 0.2, 3)
            self.handling = max(0, self.handling - 1)
        if self.turn_samples:
            rate = rate + np.array([0.0, math.pi / 2, 0.0])
            self.turn_samples -= 1
        raw_accel = self.accel_scale * (self.mount.T @ accel) + self.accel_bias
        raw_gyro = self.gyro_mount.T @ rate + self.gyro_bias
        return raw_gyro, raw_accel


def run(fake):
    return calibrate_imu.calibrate(fake.read_motion, fake.wait, say=lambda *_: None, sleep=lambda _: None)


class FitAccelPosesTest(unittest.TestCase):
    def test_tilted_poses_give_exact_bias_and_scale(self):
        rng = np.random.default_rng(3)
        bias, scale = np.array([0.04, -0.03, 0.02]), np.array([1.03, 0.96, 1.01])
        means = [scale * (tilt(rng, 12) @ np.array(p, float)) + bias for p in POSE_ACCEL]
        got_bias, got_scale, error = fit.fit_accel_poses(means)
        self.assertTrue(np.allclose(got_bias, bias, atol=1e-9))
        self.assertTrue(np.allclose(got_scale, scale, atol=1e-9))
        self.assertLess(error, 1e-9)
        # The six-face fit, which assumes exact poses, is off by about 1%.
        _, face_scale, _ = fit.fit_accel_six_face([[m] for m in means])
        self.assertGreater(np.abs(face_scale - scale).max(), 0.005)


class CalibrateImuTest(unittest.TestCase):
    def test_hand_held_recovers_mounting_bias_and_scale(self):
        mount = q_to_R(q_from_euler(math.radians(3), math.radians(-90), math.radians(180)))
        fake = HandHeldImu(mount)
        section, problems = run(fake)
        self.assertEqual(problems, [])
        self.assertTrue(section["verified"])
        self.assertTrue(np.allclose(section["accel_bias_g"], fake.accel_bias, atol=0.005))
        self.assertTrue(np.allclose(section["accel_scale"], fake.accel_scale, atol=0.005))
        self.assertTrue(np.allclose(section["gyro_bias_rad_s"], fake.gyro_bias, atol=0.003))
        # Level comes from three holds, each off by up to 0.6 degrees.
        R = np.asarray(section["body_rotation"])
        down = R @ (fake.mount.T @ np.array([0.0, 0.0, 1.0]))
        self.assertLess(math.degrees(math.acos(min(1.0, down[2]))), 0.6)

    def test_level_holds_that_disagree_fail(self):
        section, problems = run(HandHeldImu(np.eye(3), level_error_deg=6.0))
        self.assertFalse(section["verified"])
        self.assertTrue(any("level holds differ" in p for p in problems), problems)

    def test_a_vehicle_that_never_settles_fails(self):
        section, problems = run(HandHeldImu(np.eye(3), never_steady=True))
        self.assertTrue(section is None or not section["verified"])
        self.assertTrue(any("not held steady" in p for p in problems), problems)

    def test_gyro_axes_that_differ_from_the_accelerometer_fail(self):
        swapped = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])
        section, problems = run(HandHeldImu(np.eye(3), gyro_mount=swapped))
        self.assertFalse(section["verified"])
        self.assertTrue(any("gyro_rotation" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
