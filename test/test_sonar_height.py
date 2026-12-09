"""Down sonar height: only fresh, level, possible and confirmed readings count."""

import math
import unittest

from raspberry_pi.stabilization.sonar_height import SonarHeight


class SonarHeightTest(unittest.TestCase):
    def setUp(self):
        self.s = SonarHeight()

    def add(self, t, range_m, tilt_deg=0.0, age=0.1):
        return self.s.add(t - age, range_m, math.radians(tilt_deg), t)

    def test_first_height_needs_two_agreeing_readings(self):
        self.assertEqual(self.add(1.0, 0.10), "unconfirmed")
        self.assertIsNone(self.s.height(1.0))
        self.assertEqual(self.add(2.0, 0.11), "accepted")
        t, h = self.s.height(2.0)
        self.assertAlmostEqual(h, 0.11 + 0.095)

    def test_rejects_no_echo_stale_repeats_tilt_and_impossible(self):
        self.assertEqual(self.add(1.0, None), "no_echo")
        self.assertEqual(self.add(1.0, 0.1, age=1.5), "stale")
        self.assertEqual(self.add(2.0, 0.1), "unconfirmed")
        self.assertEqual(self.s.add(1.5, 0.1, 0.0, 2.1), "repeat")  # measured before the last one
        self.assertEqual(self.add(3.0, 0.1, tilt_deg=12), "tilted")
        self.assertEqual(self.add(4.0, 2.5), "impossible")  # deeper than the water
        self.assertEqual(self.add(5.0, 0.01), "impossible")  # under the sensor's 2 cm minimum range

    def test_a_jump_is_rejected_and_two_agreeing_jumps_replace_the_track(self):
        self.add(1.0, 0.10)
        self.add(1.5, 0.10)
        self.assertEqual(self.add(2.0, 0.60), "jump")  # 0.5 m in 0.5 s
        self.assertAlmostEqual(self.s.height(2.0)[1], 0.195)
        self.assertEqual(self.add(2.5, 0.40), "jump")  # does not agree with 0.60 either
        self.assertEqual(self.add(3.0, 0.41), "accepted")  # agrees with 0.40: the new track
        self.assertAlmostEqual(self.s.height(3.0)[1], 0.505)

    def test_slow_drift_is_followed(self):
        self.add(0.0, 0.10)
        self.add(1.0, 0.10)
        for i in range(2, 10):  # 3 cm/s for 8 s
            self.assertEqual(self.add(float(i), 0.10 + 0.03 * (i - 1)), "accepted")

    def test_old_height_expires(self):
        self.add(0.0, 0.10)
        self.add(1.0, 0.10)
        self.assertIsNotNone(self.s.height(8.0))
        self.assertIsNone(self.s.height(9.5))
        self.assertEqual(self.add(20.0, 0.30), "unconfirmed")  # an old track judges nothing


if __name__ == "__main__":
    unittest.main()
