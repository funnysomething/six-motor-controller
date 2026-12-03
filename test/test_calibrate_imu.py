"""The IMU bench tool against a fake IMU held by hand: poses off by up to 10 degrees, tremor."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from raspberry_pi.stabilization import calibrate_imu
from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.calibration import imu as fit
from raspberry_pi.stabilization.mathutil import q_from_euler, q_to_R

# Specific force in vehicle axes, in g, for each pose in calibrate_imu.POSES.
POSE_ACCEL = [(0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 1, 0)]


def tilt(rng, degrees):
    """A random rotation of up to `degrees` about a horizontal-ish axis."""
    roll, pitch = rng.uniform(-1, 1, 2) * math.radians(degrees) / math.sqrt(2)
    return q_to_R(q_from_euler(roll, pitch, 0.0))


class HandHeldImu:
    """A fake IMU in a vehicle held by hand, on a simulated clock.

    Each capture starts with 1 s of handling, then settles into a hold with
    tremor. Poses are off by up to `pose_error_deg`; level holds by up to
    `level_error_deg`. Every read takes `read_s` of clock time, as I2C does.
    """

    def __init__(self, mount, gyro_mount=None, pose_error_deg=10.0, level_error_deg=0.6,
                 tremor_rad_s=0.01, never_steady=False, seed=1, turn_deg=90.0, gyro_gain=1.0,
                 read_s=0.003):
        self.mount = mount  # vehicle axes = mount @ sensor axes
        self.gyro_mount = mount if gyro_mount is None else gyro_mount
        self.accel_bias = np.array([0.03, -0.02, 0.05])
        self.accel_scale = np.array([1.02, 0.97, 1.01])
        self.gyro_bias = np.radians([0.8, -0.5, 0.3])
        self.rng = np.random.default_rng(seed)
        self.pose_error, self.level_error = pose_error_deg, level_error_deg
        self.tremor = tremor_rad_s
        self.never_steady = never_steady
        self.turn_deg, self.gyro_gain = turn_deg, gyro_gain
        self.read_s = read_s
        self.now = 0.0
        self.accel_body = np.array(POSE_ACCEL[0], dtype=float)
        self.handling_until = 0.0
        self.turn_start = None

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def wait(self, message):
        self.handling_until = self.now + 1.0
        if message.startswith("Step 2."):
            pose = int(message[7]) - 1
            self.accel_body = tilt(self.rng, self.pose_error) @ np.array(POSE_ACCEL[pose], dtype=float)
        elif message.startswith("Step 3."):
            self.accel_body = tilt(self.rng, self.level_error) @ np.array(POSE_ACCEL[0], dtype=float)
        elif message.startswith("Step 4"):
            self.accel_body = np.array(POSE_ACCEL[0], dtype=float)
            self.handling_until = self.now
            self.turn_start = self.now + 0.5  # still for 0.5 s, then nose up over 1 s

    def read_motion(self):
        self.now += self.read_s
        rate = self.rng.normal(0, self.tremor, 3)
        accel = self.accel_body + self.rng.normal(0, 0.01, 3)
        if self.now < self.handling_until or self.never_steady:
            rate = rate + self.rng.normal(0, 0.3, 3)
            accel = accel + self.rng.normal(0, 0.2, 3)
        if self.turn_start is not None:
            # Nose up by `turn_deg` about +Y: level (0, 0, -1) g turns toward (1, 0, 0) g.
            progress = min(1.0, max(0.0, self.now - self.turn_start))
            if 0.0 < self.now - self.turn_start < 1.0:
                rate = rate + np.array([0.0, math.radians(self.turn_deg), 0.0])
            done = math.radians(self.turn_deg) * progress
            accel = np.array([math.sin(done), 0.0, -math.cos(done)]) + self.rng.normal(0, 0.01, 3)
        raw_accel = self.accel_scale * (self.mount.T @ accel) + self.accel_bias
        raw_gyro = self.gyro_gain * (self.gyro_mount.T @ rate) + self.gyro_bias
        return raw_gyro, raw_accel


def run(fake):
    return calibrate_imu.calibrate(fake.read_motion, fake.wait, say=lambda *_: None,
                                   sleep=fake.sleep, clock=fake.clock)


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

    def test_a_partial_turn_passes_when_the_gyro_agrees(self):
        section, problems = run(HandHeldImu(np.eye(3), turn_deg=60.0))
        self.assertEqual(problems, [])

    def test_a_gyro_that_reads_low_fails(self):
        section, problems = run(HandHeldImu(np.eye(3), turn_deg=90.0, gyro_gain=0.66))
        self.assertFalse(section["verified"])
        self.assertTrue(any("gyro measured 59 deg for a 90 deg turn" in p for p in problems), problems)

    def test_slow_reads_still_measure_the_turn(self):
        # 15 ms per read is slower than 100 Hz. Integrating with a fixed 10 ms
        # step read 0.66 of the turn, as on the Pi; the sample times fix it.
        section, problems = run(HandHeldImu(np.eye(3), read_s=0.015))
        self.assertEqual(problems, [])

    def test_a_small_turn_fails(self):
        section, problems = run(HandHeldImu(np.eye(3), turn_deg=30.0))
        self.assertTrue(any("step 4 turned 30 deg" in p for p in problems), problems)

    def test_gyro_axes_that_differ_from_the_accelerometer_fail(self):
        swapped = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])
        section, problems = run(HandHeldImu(np.eye(3), gyro_mount=swapped))
        self.assertFalse(section["verified"])
        self.assertTrue(any("gyro_rotation" in p for p in problems), problems)


class OverwriteTest(unittest.TestCase):
    def section(self, level_tilt_deg=0.0):
        R = q_to_R(q_from_euler(math.radians(level_tilt_deg), 0.0, 0.0))
        return {"body_rotation": R.tolist(), "gyro_bias_rad_s": [0.01, 0, 0],
                "accel_bias_g": [0.02, 0, 0], "accel_scale": [1.01, 1, 1], "verified": True}

    def test_save_replaces_the_file_only_when_asked(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vehicle.json"
            P.save(P.make_params(), path)
            with self.assertRaises(FileExistsError):
                P.save(P.make_params(), path)
            new, _ = calibrate_imu.apply_section(P.load(path), self.section())
            P.save(new, path, overwrite=True)
            self.assertEqual(P.load(path)["imu"]["accel_bias_g"], [0.02, 0, 0])
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["vehicle.json"])

    def test_small_level_change_keeps_the_dive(self):
        params = P.make_params({"hydro": {"verified": True}, "motor": {"verified": True}})
        new, notes = calibrate_imu.apply_section(params, self.section(0.3))
        self.assertEqual(notes, [])
        self.assertTrue(new["hydro"]["verified"] and new["motor"]["verified"])

    def test_level_change_after_a_dive_asks_for_a_new_dive(self):
        params = P.make_params({"hydro": {"verified": True}, "motor": {"verified": True}})
        new, notes = calibrate_imu.apply_section(params, self.section(2.0))
        self.assertFalse(new["hydro"]["verified"] or new["motor"]["verified"])
        self.assertIn("run the calibration dive again", notes[0])
        self.assertTrue(params["hydro"]["verified"])  # the input is not changed


if __name__ == "__main__":
    unittest.main()
