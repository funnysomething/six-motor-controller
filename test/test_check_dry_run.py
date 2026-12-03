"""The dry-run checker against the real command server with a scripted status."""

import contextlib
import io
import unittest

from raspberry_pi.stabilization.runtime import check_dry_run
from raspberry_pi.stabilization.runtime.command_server import CommandServer


def status(overruns=0, imu_age=10.0, misses=0, firmware=2, sonar=(0.8, 0.4, 0.9), mode="HOLD"):
    return {"t": 1.0, "mode": mode, "reason": "", "overruns": overruns, "imu_age_ms": imu_age,
            "imu_errors": 0, "link_misses": misses, "firmware_status": firmware,
            "sonar_m": list(sonar), "rpy_deg": [0.5, -0.3, 10.0], "pressure_rise_hPa": 0.1}


class CheckDryRunTest(unittest.TestCase):
    def run_against(self, statuses):
        feed = iter(statuses)
        last = {}

        def status_fn():
            last.update(next(feed, last))
            return dict(last)

        server = CommandServer(status_fn, host="127.0.0.1", port=0).start()
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = check_dry_run.main(["--port", str(server.port), "--seconds", "0.3", "--interval", "0.05"])
            return code, out.getvalue(), list(server.pending())
        finally:
            server.close()

    def test_a_good_run_passes_and_stops_controlsd(self):
        code, out, commands = self.run_against([status(mode="DISARMED")] + [status()] * 10)
        self.assertEqual(code, 0, out)
        self.assertIn("Dry run PASSED", out)
        self.assertEqual(commands, ["arm", "stop"])

    def test_overruns_fail(self):
        code, out, _ = self.run_against([status()] * 3 + [status(overruns=2)] * 10)
        self.assertEqual(code, 1)
        self.assertIn("FAIL control loop overruns: 2", out)

    def test_expected_abort_and_silent_sonar_in_air_still_pass(self):
        air = status(sonar=(None, None, None))
        code, out, _ = self.run_against([air] * 3 + [dict(air, mode="ABORT", reason="descent timed out")] * 10)
        self.assertEqual(code, 0, out)
        self.assertIn("WARN sonar", out)
        self.assertIn("aborted, as expected", out)

    def test_old_firmware_warns(self):
        code, out, _ = self.run_against([status(firmware=1)] * 10)
        self.assertEqual(code, 0)
        self.assertIn("WARN ESP32 status version: 1", out)


if __name__ == "__main__":
    unittest.main()
