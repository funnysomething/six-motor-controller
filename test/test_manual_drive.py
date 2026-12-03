"""Six-axis manual drive: the mixer and its GUI tab."""

import time
import unittest

import numpy as np

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.manual import AXES, ManualMixer
from test.test_motor_gui import Controller, tk

MAP = {"motor": {"pi_motor": [5, 4, 2, 6, 1, 3], "polarity": [-1, -1, -1, -1, -1, 1], "map_verified": True}}


class MixerTest(unittest.TestCase):
    def setUp(self):
        self.mixer = ManualMixer(P.make_params(MAP))

    def test_each_axis_moves_only_that_axis(self):
        for axis in range(6):
            for sign in (1, -1):
                demand = np.zeros(6)
                demand[axis] = sign
                wrench = self.mixer.wrench(demand) / self.mixer.full_scale
                self.assertAlmostEqual(wrench[axis], sign, delta=0.02, msg=AXES[axis])
                others = np.delete(wrench, axis)
                self.assertLess(np.abs(others).max(), 0.05, AXES[axis])

    def test_full_scale_reaches_the_power_limit_and_no_further(self):
        for power in (100, 40):
            self.mixer.set_power(power)
            for axis in range(6):
                speeds = self.mixer.pi_speeds(np.eye(6)[axis])
                self.assertLessEqual(max(abs(v) for v in speeds), power)
                self.assertGreaterEqual(max(abs(v) for v in speeds), power * 0.85, AXES[axis])
            speeds = self.mixer.pi_speeds(np.ones(6))
            self.assertLessEqual(max(abs(v) for v in speeds), power)

    def test_combined_demand_keeps_its_direction(self):
        demand = np.array([1, 0, 1, 0, 0, 0.5])
        wrench = self.mixer.wrench(demand) / self.mixer.full_scale
        ratio = wrench[[0, 2, 5]] / demand[[0, 2, 5]]
        self.assertLess(np.ptp(ratio), 0.05)

    def test_surge_uses_the_pi_motor_map(self):
        speeds = self.mixer.pi_speeds([1, 0, 0, 0, 0, 0])
        # T1 and T2 are Pi motors 5 and 4; both have polarity -1.
        self.assertEqual([i for i, v in enumerate(speeds) if v], [3, 4])
        self.assertTrue(all(speeds[i] < 0 for i in (3, 4)))


@unittest.skipIf(tk is None, "Optional Tk is not installed")
class DriveTabTest(unittest.TestCase):
    def setUp(self):
        from raspberry_pi.motor_control import MotorGui
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"No Tk display: {error}")
        self.root.withdraw()
        self.controller = Controller()
        self.mixer = ManualMixer(P.make_params(MAP))
        self.app = MotorGui(self.root, self.controller, mixer=self.mixer)

    def tearDown(self):
        if self.app.worker is not None:
            self.app.worker.join(timeout=2)
        for callback in self.root.tk.call("after", "info"):
            self.root.after_cancel(callback)
        self.root.destroy()

    def wait_until(self, condition):
        deadline = time.monotonic() + 2
        while not condition() and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.005)
        self.assertTrue(condition(), "GUI action did not complete")

    def test_slider_drives_and_stop_ends_drive(self):
        self.app.drive_enabled.set(True)
        self.app.toggle_drive()
        self.app.axis_values[2].set(60)  # heave down
        expected = self.mixer.pi_speeds([0, 0, 0.6, 0, 0, 0])
        self.wait_until(lambda: self.controller.speeds == expected)
        self.app.stop()
        self.wait_until(lambda: self.controller.speeds == (0,) * 6 and not self.app.busy)
        self.assertFalse(self.app.drive_enabled.get())

    def test_held_key_adds_demand_and_release_clears_it(self):
        self.app.drive_enabled.set(True)
        self.app.toggle_drive()
        self.app.held_keys.add("w")
        expected = self.mixer.pi_speeds([0.5, 0, 0, 0, 0, 0])
        self.wait_until(lambda: self.controller.speeds == expected)
        self.app.clear_drive_keys()
        self.wait_until(lambda: self.controller.speeds == (0,) * 6)

    def test_no_mixer_leaves_drive_off(self):
        from raspberry_pi.motor_control import MotorGui
        root = tk.Tk()
        root.withdraw()
        try:
            app = MotorGui(root, Controller(), drive_notice="map not verified")
            self.assertEqual(str(app.drive_toggle.cget("state")), "disabled")
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
