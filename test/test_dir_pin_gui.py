"""Host tests: the DIR pin GUI changes pins without changing the I2C PWM frame."""

import unittest

from raspberry_pi import dir_pin_gui
from raspberry_pi import motor_control as motors


class FakePwm:
    def __init__(self):
        self.frames = []
        self.ultrasonic_samples = (None, None, None)

    def set_percentages(self, values):
        self.frames.append(tuple(values))


class Output:
    def __init__(self, pin, initial_value):
        self.value = initial_value

    def on(self):
        self.value = True

    def off(self):
        self.value = False

    def close(self):
        pass


class DirPinsTests(unittest.TestCase):
    def setUp(self):
        self.pwm = FakePwm()
        self.controller = motors.MotorController(self.pwm, Output, start_heartbeat=False)
        self.addCleanup(self.controller.close)
        self.pins = dir_pin_gui.DirPins(self.controller)
        self.pwm.frames.clear()

    def levels(self):
        return [output.value for output in self.controller.outputs]

    def test_each_pin_set_individually_without_pwm_writes(self):
        self.assertEqual(self.pins.set_pins({2: True}), "")
        self.assertEqual(self.levels(), [False, False, True, False, False, False])
        self.assertEqual(self.pins.set_pins({5: True, 2: False}), "")
        self.assertEqual(self.levels(), [False, False, False, False, False, True])
        self.assertEqual(self.pwm.frames, [])
        self.assertEqual(self.controller.output_sample[1], (0, 0, 0, 0, 0, 1))

    def test_refuses_when_pwm_nonzero(self):
        self.controller.speeds = (10, 0, 0, 0, 0, 0)
        self.assertIn("not zero", self.pins.set_pins({0: True}))
        self.assertEqual(self.levels(), [False] * 6)

    def test_refuses_after_fault(self):
        self.controller.fault = OSError("link lost")
        self.assertIn("stopped", self.pins.set_pins({0: True}))
        self.assertEqual(self.levels(), [False] * 6)


if __name__ == "__main__":
    unittest.main()
