"""Host tests for the motor map window's logic: answers to a map, and the map into the files."""

import json
import os
import tempfile
import unittest

import numpy as np

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.identify_motors import JET
from raspberry_pi.stabilization.motor_map_gui import (
    SimulatedController, Spinner, check, read_map, remap, save_map, verify_command)

# A rewired vehicle: Pi motor -> (thruster, sign of force along its axis for a positive command).
WIRING = {1: (3, -1), 2: (6, 1), 3: (1, -1), 4: (5, 1), 5: (4, -1), 6: (2, 1)}


def jet_for(params, thruster, sign):
    force = np.asarray(params["thrusters"][thruster - 1]["axis"], dtype=float) * sign
    return next(k for k, v in JET.items() if np.dot(v, -force) > 0.5)


def answers_for(params, wiring):
    """What a careful operator picks after spinning each Pi motor + and -."""
    return {m: (t, jet_for(params, t, s), jet_for(params, t, -s)) for m, (t, s) in wiring.items()}


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.params = P.make_params()

    def test_full_answers_give_the_wiring(self):
        result, problems = check(answers_for(self.params, WIRING), self.params["thrusters"])
        self.assertEqual(problems, [])
        self.assertTrue(result.complete)
        for m, (t, sign) in WIRING.items():
            self.assertEqual(result.pi_motor[t - 1], m)
            # Pushing along +axis needs a Pi command of polarity * forward_sign.
            pi_motor, command = verify_command({"motor": {"pi_motor": result.pi_motor, "polarity": result.polarity},
                                                "thrusters": self.params["thrusters"]}, t - 1, 30)
            self.assertEqual(pi_motor, m)
            self.assertEqual(np.sign(command) * sign, 1)

    def test_missing_answers_block_save_without_never_ran_noise(self):
        answers = answers_for(self.params, WIRING)
        answers[4] = (5, answers[4][1], None)
        del answers[6]
        result, problems = check(answers, self.params["thrusters"])
        self.assertFalse(result.complete)
        self.assertEqual(len(problems), 2)
        self.assertIn("Pi motor 4 (T5)", problems[0])
        self.assertIn("Pi motor 6", problems[1])

    def test_duplicate_thruster_and_same_jet_both_ways_are_problems(self):
        answers = answers_for(self.params, WIRING)
        answers[2] = answers[1]
        answers[3] = (1, "b", "b")
        result, problems = check(answers, self.params["thrusters"])
        self.assertFalse(result.complete)
        self.assertTrue(any("T3 ran for Pi motors 1 and 2" in p for p in problems))
        self.assertTrue(any("DIR pin 3" in p for p in problems))


class FilesTest(unittest.TestCase):
    def setUp(self):
        self.params = P.make_params()
        self.result, _ = check(answers_for(self.params, WIRING), self.params["thrusters"])
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, name, data):
        path = os.path.join(self.dir.name, name)
        with open(path, "w") as handle:
            json.dump(data, handle)
        return path

    def test_remap_keeps_other_sections_and_flips_compass_columns(self):
        data = P.make_params()
        data["motor"]["polarity"] = [1, 1, 1, 1, 1, 1]
        data["motor"]["water_scale"] = [1.0, 1.0, 1.0, 0.75, 1.0, 1.0]
        data["imu"]["mag_motor_comp"] = [[0.1 * (i + 1) for i in range(6)] for _ in range(3)]
        data["hydro"]["verified"] = True
        out = remap(data, self.result)
        self.assertEqual(out["motor"]["pi_motor"], self.result.pi_motor)
        self.assertEqual(out["motor"]["polarity"], self.result.polarity)
        self.assertTrue(out["motor"]["map_verified"])
        self.assertEqual(out["motor"]["water_scale"], data["motor"]["water_scale"])
        self.assertTrue(out["hydro"]["verified"])
        for i, polarity in enumerate(self.result.polarity):
            self.assertAlmostEqual(out["imu"]["mag_motor_comp"][0][i], 0.1 * (i + 1) * polarity)
        self.assertEqual(data["motor"]["pi_motor"], [1, 2, 3, 4, 5, 6])  # input untouched

    def test_save_writes_every_file_with_backups(self):
        paths = [self.write(name, P.make_params()) for name in ("motors.json", "imu.json", "vehicle.json")]
        backups = save_map(paths, self.result, stamp="test")
        self.assertEqual(backups, [p + ".before-remap-test" for p in paths])
        for path, backup in zip(paths, backups):
            self.assertEqual(read_map(path), (self.result.pi_motor, self.result.polarity))
            self.assertEqual(read_map(backup)[0], [1, 2, 3, 4, 5, 6])
            P.load(path)

    def test_a_bad_file_leaves_every_file_unchanged(self):
        good = self.write("motors.json", P.make_params())
        bad = self.write("imu.json", {"schema": 99})
        with self.assertRaises(ValueError):
            save_map([good, bad], self.result, stamp="test")
        self.assertEqual(read_map(good)[0], [1, 2, 3, 4, 5, 6])
        self.assertFalse(os.path.exists(good + ".before-remap-test"))


class SpinnerTest(unittest.TestCase):
    def test_spin_runs_one_motor_then_stops(self):
        controller, lines, seen = SimulatedController(), [], []
        original = controller.set_speeds
        controller.set_speeds = lambda v: (seen.append(list(v)), original(v))
        spinner = Spinner(controller, lines.append)
        self.assertTrue(spinner.spin(3, -25, 0.05))
        self.assertFalse(spinner.spin(4, 25, 0.05))  # one at a time
        spinner.thread.join(2)
        self.assertEqual(seen[0], [0, 0, -25, 0, 0, 0])
        self.assertEqual(seen[-1], [0] * 6)
        self.assertIsNone(spinner.active)

    def test_stop_ends_a_long_spin(self):
        controller = SimulatedController()
        spinner = Spinner(controller, lambda _line: None)
        spinner.spin(1, 30, 5.0)
        spinner.stop()
        spinner.thread.join(1)
        self.assertFalse(spinner.busy)
        self.assertEqual(controller.speeds, [0] * 6)


if __name__ == "__main__":
    unittest.main()
