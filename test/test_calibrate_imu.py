"""The IMU bench tool against a fake IMU mounted at a known rotation, bias and scale."""

import math
import unittest

import numpy as np

from raspberry_pi.stabilization import calibrate_imu
from raspberry_pi.stabilization.mathutil import q_from_euler, q_to_R

# Specific force in vehicle axes, in g, for each pose in calibrate_imu.POSES.
POSE_ACCEL = [(0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 1, 0)]


class FakeImu:
    def __init__(self, mount, gyro_mount=None, rng=None):
        self.mount = mount  # vehicle axes = mount @ sensor axes
        self.gyro_mount = mount if gyro_mount is None else gyro_mount
        self.accel_bias = np.array([0.03, -0.02, 0.05])
        self.accel_scale = np.array([1.02, 0.97, 1.01])
        self.gyro_bias = np.radians([0.8, -0.5, 0.3])
        self.rng = rng or np.random.default_rng(1)
        self.accel_body = np.array(POSE_ACCEL[0], dtype=float)
        self.turn_samples = 0

    def wait(self, message):
        if message.startswith("Step 2."):
            self.accel_body = np.array(POSE_ACCEL[int(message[7]) - 1], dtype=float)
        elif message.startswith("Step 3"):
            self.accel_body = np.array(POSE_ACCEL[0], dtype=float)
            self.turn_samples = 100  # 90 deg nose up over 1 s

    def read_motion(self):
        rate = np.zeros(3)
        if self.turn_samples:
            rate = np.array([0.0, math.pi / 2, 0.0])
            self.turn_samples -= 1
        accel = self.accel_scale * (self.mount.T @ self.accel_body) + self.accel_bias
        gyro = self.gyro_mount.T @ rate + self.gyro_bias
        return gyro + self.rng.normal(0, 0.002, 3), accel + self.rng.normal(0, 0.004, 3)


def run(fake):
    return calibrate_imu.calibrate(fake.read_motion, fake.wait, say=lambda *_: None, sleep=lambda _: None)


class CalibrateImuTest(unittest.TestCase):
    def test_recovers_mounting_bias_and_scale(self):
        mount = q_to_R(q_from_euler(math.radians(3), math.radians(-90), math.radians(180)))
        fake = FakeImu(mount)
        section, problems = run(fake)
        self.assertEqual(problems, [])
        self.assertTrue(section["verified"])
        self.assertTrue(np.allclose(section["body_rotation"], mount, atol=0.01))
        self.assertTrue(np.allclose(section["accel_bias_g"], fake.accel_bias, atol=0.005))
        self.assertTrue(np.allclose(section["accel_scale"], fake.accel_scale, atol=0.005))
        self.assertTrue(np.allclose(section["gyro_bias_rad_s"], fake.gyro_bias, atol=0.002))

    def test_gyro_axes_that_differ_from_the_accelerometer_fail(self):
        mount = np.eye(3)
        swapped = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])
        section, problems = run(FakeImu(mount, gyro_mount=swapped))
        self.assertFalse(section["verified"])
        self.assertTrue(any("gyro_rotation" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
