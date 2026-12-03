"""Host tests for the motor identification tool, with a fake operator watching fake wiring."""

import unittest

import numpy as np

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.allocation import thrust_maps, to_pi_order
from raspberry_pi.stabilization.identify_motors import JET, analyse, apply_to_params, identify, verify


class FakeVehicle:
    """Pi motor m drives thruster wiring[m] = (thruster 1-6, sign of force along its axis).

    `dir_broken` lists Pi motors whose DIR pin does not reach their driver.
    `label_mistakes` maps a true thruster to the label the operator gives.
    """

    def __init__(self, wiring, dir_broken=(), label_mistakes=None):
        self.params = P.make_params()
        self.wiring = wiring
        self.dir_broken = set(dir_broken)
        self.label_mistakes = label_mistakes or {}
        self.current = None

    def force_axis(self, thruster):
        return np.asarray(self.params["thrusters"][thruster - 1]["axis"], dtype=float)

    def spin(self, pi_motor, percent):
        thruster, sign = self.wiring[pi_motor]
        direction = 1 if pi_motor in self.dir_broken else (1 if percent > 0 else -1)
        force = self.force_axis(thruster) * sign * direction
        jet = next(k for k, v in JET.items() if np.dot(v, -force) > 0.5)
        self.current = (thruster, jet)

    def read(self, prompt):
        thruster, jet = self.current
        if "Which thruster" in prompt:
            return str(self.label_mistakes.get(thruster, thruster))
        if "water jet" in prompt:
            return jet
        raise AssertionError(prompt)

    def verify_reader(self, expected_jets):
        def read(prompt):
            thruster, jet = self.current
            return "y" if jet == expected_jets[thruster] else "n"
        return read


SCRAMBLED = {1: (4, 1), 2: (6, -1), 3: (1, 1), 4: (5, -1), 5: (2, 1), 6: (3, -1)}


class IdentifyMotorsTest(unittest.TestCase):
    def test_scrambled_wiring_is_found_and_verified(self):
        vehicle = FakeVehicle(SCRAMBLED)
        result = analyse(identify(vehicle.spin, vehicle.read), vehicle.params["thrusters"])
        self.assertTrue(result.complete, result.problems)
        self.assertEqual(result.pi_motor, [3, 5, 6, 1, 4, 2])
        params = apply_to_params(P.make_params(), result)
        expected = {t: next(k for k, v in JET.items() if np.dot(v, vehicle.force_axis(t)) < -0.5)
                    for t in range(1, 7)}
        self.assertEqual(verify(vehicle.spin, params, vehicle.verify_reader(expected)), [])

    def test_stabilizer_output_pushes_the_right_way_after_mapping(self):
        vehicle = FakeVehicle(SCRAMBLED)
        params = apply_to_params(P.make_params(), analyse(identify(vehicle.spin, vehicle.read),
                                                          vehicle.params["thrusters"]))
        maps = thrust_maps(params)
        for thruster in range(1, 7):
            percents = [0.0] * 6
            percents[thruster - 1] = maps[thruster - 1].to_percent(0.5)  # +0.5 N along +axis
            pi = to_pi_order(percents, params)
            pi_motor = next(i + 1 for i, v in enumerate(pi) if v)
            vehicle.spin(pi_motor, pi[pi_motor - 1])
            ran, jet = vehicle.current
            self.assertEqual(ran, thruster)
            self.assertLess(np.dot(JET[jet], vehicle.force_axis(thruster)), -0.5)  # jet opposes +axis

    def test_dir_pin_on_wrong_driver_is_reported(self):
        vehicle = FakeVehicle(SCRAMBLED, dir_broken={4})
        result = analyse(identify(vehicle.spin, vehicle.read), vehicle.params["thrusters"])
        self.assertFalse(result.complete)
        self.assertTrue(any("DIR pin 4" in p for p in result.problems), result.problems)
        with self.assertRaises(ValueError):
            apply_to_params(P.make_params(), result)

    def test_label_that_contradicts_the_jet_is_reported(self):
        vehicle = FakeVehicle(SCRAMBLED, label_mistakes={1: 6, 6: 1})
        result = analyse(identify(vehicle.spin, vehicle.read), vehicle.params["thrusters"])
        self.assertTrue(any("should blow" in p for p in result.problems), result.problems)

    def test_unverified_map_blocks_arming(self):
        params = P.make_params()
        for name in ("imu", "sonar", "motor", "hydro"):
            params[name]["verified"] = True
        with self.assertRaises(RuntimeError) as caught:
            P.require_verified(params)
        self.assertIn("identify_motors", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
