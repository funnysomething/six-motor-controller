"""controlsd records the AI camera during every run, and the recording can never hold up the motors."""

import contextlib
import io
import json
import os
from pathlib import Path
import signal
import stat
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

from raspberry_pi.stabilization import params as P
from raspberry_pi.stabilization.runtime import controlsd
from raspberry_pi.stabilization.runtime.vision_recorder import VisionRecorder, paths_for

ROOT = Path(__file__).resolve().parents[1]

# Stands in for run_imx500_seg.sh: writes its arguments and, like the real runner once the camera and the
# network work, a frame line with network output; then the video when stopped with SIGINT.
LAUNCHER_TEMPLATE = """#!{python}
import json, signal, sys, time
args = sys.argv[1:]
value = lambda name: args[args.index(name) + 1]
with open(value('--log') + '.args', 'w') as handle:
    json.dump(args, handle)
def finish(*_):
    open(value('--video'), 'w').write('video')
    sys.exit(0)
signal.signal(signal.SIGINT, finish)
time.sleep({load_s})
{frames}
time.sleep(60)
"""
FRAME = """with open(value('--log'), 'a') as log:
    log.write(json.dumps(dict(field_of_view=dict(status='full'))) + chr(10))
    log.write(json.dumps(dict(t_mono=time.monotonic(), network_output=False)) + chr(10))
    log.write(json.dumps(dict(t_mono=time.monotonic(), network_output=True)) + chr(10))"""


def launcher_text(load_s=0.0, frames=True, exit_code=None):
    body = FRAME if frames else ("sys.exit(%d)" % exit_code if exit_code is not None else "")
    return LAUNCHER_TEMPLATE.format(python=sys.executable, load_s=load_s, frames=body)


FAKE_LAUNCHER = launcher_text()


def write_launcher(directory, text=FAKE_LAUNCHER):
    path = Path(directory) / "launcher"
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def wait_for(path, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not os.path.exists(path):
        if time.monotonic() > deadline:
            raise AssertionError(f"{path} never appeared")
        time.sleep(0.02)


class VisionRecorderTest(unittest.TestCase):
    def test_names_follow_the_controlsd_log(self):
        self.assertEqual(paths_for("logs/seq-dof_check-20261208-101500.jsonl"),
                         dict(log="logs/seq-dof_check-20261208-101500-vision.jsonl",
                              video="logs/seq-dof_check-20261208-101500-vision.mp4",
                              out="logs/seq-dof_check-20261208-101500-vision.out",
                              raw="logs/seq-dof_check-20261208-101500-vision-raw.mp4"))

    def test_raw_video_is_requested_only_when_asked(self):
        self.assertNotIn("--raw-video", VisionRecorder("x.jsonl").command())
        command = VisionRecorder("x.jsonl", raw=True).command()
        self.assertEqual(command[command.index("--raw-video") + 1], "x-vision-raw.mp4")

    def test_records_until_stopped_and_closes_the_video(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VisionRecorder(os.path.join(directory, "logs", "run.jsonl"),
                                      launcher=write_launcher(directory))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIs(recorder.start(), recorder)
            wait_for(recorder.paths["log"] + ".args")
            args = json.loads(Path(recorder.paths["log"] + ".args").read_text())
            self.assertEqual(args[args.index("--watch-pid") + 1], str(os.getpid()))
            self.assertEqual(args[args.index("--video") + 1], recorder.paths["video"])
            self.assertIn("--hoop", args)
            self.assertTrue(recorder.running())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(recorder.stop(), 0)
            self.assertFalse(recorder.running())
            self.assertEqual(Path(recorder.paths["video"]).read_text(), "video")

    def test_runs_at_low_priority_in_its_own_session(self):
        with tempfile.TemporaryDirectory() as directory:
            launcher = write_launcher(directory, f"#!{sys.executable}\n"
                                                 "import os, sys, time\n"
                                                 "open(sys.argv[sys.argv.index('--log') + 1] + '.who', 'w')"
                                                 ".write(f'{os.nice(0)} {os.getsid(0)}')\n"
                                                 "time.sleep(60)\n")
            recorder = VisionRecorder(os.path.join(directory, "run.jsonl"), launcher=launcher)
            with contextlib.redirect_stdout(io.StringIO()):
                recorder.start()
            try:
                wait_for(recorder.paths["log"] + ".who")
                niceness, session = (int(v) for v in Path(recorder.paths["log"] + ".who").read_text().split())
                self.assertEqual(niceness, min(os.nice(0) + 10, 19))
                self.assertNotEqual(session, os.getsid(0))  # Ctrl-C on the terminal reaches controlsd only
            finally:
                with contextlib.redirect_stderr(io.StringIO()):
                    recorder.stop(timeout=5)

    def test_a_stuck_runner_is_killed(self):
        with tempfile.TemporaryDirectory() as directory:
            launcher = write_launcher(directory, f"#!{sys.executable}\nimport signal, time\n"
                                                 "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                                                 "signal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)\n")
            recorder = VisionRecorder(os.path.join(directory, "run.jsonl"), launcher=launcher)
            with contextlib.redirect_stdout(io.StringIO()):
                recorder.start()
            time.sleep(0.3)
            started = time.monotonic()
            with contextlib.redirect_stderr(io.StringIO()):
                code = recorder.stop(timeout=0.2)
            self.assertEqual(code, -signal.SIGKILL)
            self.assertLess(time.monotonic() - started, 10)

    def test_missing_launcher_or_existing_video_never_stops_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertIsNone(VisionRecorder(os.path.join(directory, "run.jsonl"),
                                                 launcher=Path(directory) / "missing").start())
                Path(directory, "run-vision.mp4").write_text("old")
                self.assertIsNone(VisionRecorder(os.path.join(directory, "run.jsonl"),
                                                 launcher=write_launcher(directory)).start())
            self.assertIn("not found", err.getvalue())
            self.assertIn("already exists", err.getvalue())
            self.assertEqual(Path(directory, "run-vision.mp4").read_text(), "old")

    def test_phase_file_reaches_the_runner_and_reads_back(self):
        from raspberry_pi.stabilization.runtime.vision_link import read_phase, write_phase
        self.assertNotIn("--phase-file", VisionRecorder("x.jsonl").command())
        command = VisionRecorder("x.jsonl", phase_file="/tmp/p.txt").command()
        self.assertEqual(command[command.index("--phase-file") + 1], "/tmp/p.txt")
        path = os.path.join(tempfile.mkdtemp(), "phase.txt")
        self.assertEqual(read_phase(path), "")  # not written yet: nothing drawn
        write_phase(path, "SCAN sweep left to 45 deg")
        self.assertEqual(read_phase(path), "SCAN sweep left to 45 deg")
        write_phase(os.path.join(path, "no", "dir"), "x")  # never raises

    def test_publish_path_reaches_the_runner(self):
        self.assertNotIn("--publish", VisionRecorder("x.jsonl").command())
        command = VisionRecorder("x.jsonl", publish="/tmp/v.sock").command()
        self.assertEqual(command[command.index("--publish") + 1], "/tmp/v.sock")

    def test_real_launcher_is_where_the_recorder_looks(self):
        self.assertTrue(VisionRecorder("x.jsonl").launcher.is_file())
        self.assertTrue(os.access(VisionRecorder("x.jsonl").launcher, os.X_OK))


class Fakes:
    """I2C, GPIO and the control loop replaced, so main() runs on any machine with the thrusters never driven."""

    def __init__(self, recorder_launcher, fail_on_bus=False):
        self.launcher, self.fail_on_bus = recorder_launcher, fail_on_bus
        self.vision_running_during_run = self.until = None
        self.bus_opened = False

    def modules(self):
        fake = self

        class SMBus:
            def __init__(self, bus):
                pass

            def __enter__(self):
                fake.bus_opened = True
                if fake.fail_on_bus:
                    raise OSError("no I2C bus")
                return self

            def __exit__(self, *exc):
                return False

        smbus2 = types.ModuleType("smbus2")
        smbus2.SMBus, smbus2.i2c_msg = SMBus, object()
        gpiozero = types.ModuleType("gpiozero")
        gpiozero.DigitalOutputDevice = object
        return {"smbus2": smbus2, "gpiozero": gpiozero}

    @contextlib.contextmanager
    def patched(self):
        fake = self
        from raspberry_pi import motor_control as mc
        from raspberry_pi.stabilization.runtime import hal, vision_recorder

        class Link:
            version, misses_in_row = 2, 0

            def __init__(self, *args):
                pass

            def transact(self, pwm):
                return []

        class Output:
            def __init__(self, link, outputs, **kwargs):
                self.link, self.outputs, self.enabled = link, outputs, False

            def stop(self):
                return []

        class Imu:
            optional_error = {}

            def __init__(self, bus):
                pass

        class RuntimeStub:
            def __init__(self, params, imu, output, mission, log=None, phase_file=None):
                self.mission = mission

            def handle_command(self, command, now):
                pass

            def status(self):
                return {}

            def run(self, commands=None, until=None):
                fake.until = until
                time.sleep(0.3 if until is None else max(0.0, until - time.monotonic()))
                fake.vision_running_during_run = controlsd_vision[0] is not None and controlsd_vision[0].running()

        class Server:
            port = 0

            def __init__(self, *args, **kwargs):
                pass

            def start(self):
                return self

            def pending(self):
                return []

            def close(self):
                pass

        class Pins:
            def close(self):
                pass

        controlsd_vision = [None]
        real_start = controlsd.start_vision

        def start_vision(args):
            controlsd_vision[0] = real_start(args)
            return controlsd_vision[0]

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict("sys.modules", self.modules()))
            stack.enter_context(patch.object(vision_recorder, "LAUNCHER", self.launcher))
            stack.enter_context(patch.object(VisionRecorder.__init__, "__defaults__",
                                             (True, self.launcher, 10, None, None, None)))
            stack.enter_context(patch.object(controlsd, "start_vision", start_vision))
            stack.enter_context(patch.object(controlsd, "Runtime", RuntimeStub))
            stack.enter_context(patch.object(controlsd, "CommandServer", Server))
            stack.enter_context(patch.object(hal, "Esp32Link", Link))
            stack.enter_context(patch.object(hal, "FastImu", Imu))
            stack.enter_context(patch.object(hal, "MotorOutput", Output))
            stack.enter_context(patch.object(mc, "make_gpio_factory", lambda chip=None: Pins()))
            stack.enter_context(patch.object(mc, "make_output_factory", lambda factory, kind: lambda pin, **kw: None))
            yield controlsd_vision


class ControlsdRecordsVisionTest(unittest.TestCase):
    def run_main(self, extra=(), fail_on_bus=False, launcher=FAKE_LAUNCHER):
        directory = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, ignore_errors=True))
        params = os.path.join(directory, "imu.json")
        P.save(P.make_params(), params)
        log = os.path.join(directory, "logs", "seq.jsonl")
        os.makedirs(os.path.dirname(log))
        fakes = Fakes(write_launcher(directory, launcher) if launcher else Path(directory) / "missing",
                      fail_on_bus=fail_on_bus)
        argv = ["--params", params, "--mode", "sequence",
                "--sequence", str(ROOT / "raspberry_pi/stabilization/sequences/dof_check.json"),
                "--dry-run", "--allow-unverified", "--log", log, *extra]
        out, err = io.StringIO(), io.StringIO()
        with fakes.patched() as vision, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = controlsd.main(argv)
        return code, vision[0], fakes, log, out.getvalue() + err.getvalue()

    def test_sequence_run_records_and_stops_the_camera(self):
        code, vision, fakes, log, output = self.run_main()
        self.assertEqual(code, 0, output)
        self.assertTrue(fakes.vision_running_during_run)
        self.assertFalse(vision.running())
        self.assertEqual(vision.paths["video"], log[:-len(".jsonl")] + "-vision.mp4")
        self.assertTrue(os.path.exists(vision.paths["video"]))
        self.assertIn("Recording vision", output)

    def test_waits_for_the_camera_before_the_countdown(self):
        started = time.monotonic()
        code, vision, fakes, _, output = self.run_main(launcher=launcher_text(load_s=1.0),
                                                       extra=("--max-seconds", "0.2"))
        self.assertEqual(code, 0, output)
        self.assertGreater(fakes.until - started, 1.0)  # the time limit starts after the camera is ready
        order = [output.index(text) for text in ("Waiting for the camera", "Camera ready",
                                                 "Countdown started: put the vehicle in the water now", "Ready in")]
        self.assertEqual(order, sorted(order))

    def test_camera_never_ready_never_starts_the_motors(self):
        started = time.monotonic()
        code, vision, fakes, _, output = self.run_main(launcher=launcher_text(frames=False),
                                                       extra=("--camera-timeout", "1"))
        self.assertEqual(code, 1)
        self.assertLess(time.monotonic() - started, 15)
        self.assertIn("camera not ready: no camera frame with model output after 1 s", output)
        self.assertIn("motors were not started", output)
        self.assertFalse(fakes.bus_opened)
        self.assertFalse(vision.running())

    def test_camera_failure_never_starts_the_motors(self):
        code, vision, fakes, _, output = self.run_main(launcher=launcher_text(frames=False, exit_code=1))
        self.assertEqual(code, 1)
        self.assertIn("the vision runner ended (code 1)", output)
        self.assertFalse(fakes.bus_opened)

    def test_missing_camera_software_never_starts_the_motors(self):
        code, vision, fakes, _, output = self.run_main(launcher=None)
        self.assertEqual(code, 1)
        self.assertIsNone(vision)
        self.assertIn("the camera did not start, so the motors were not started", output)
        self.assertFalse(fakes.bus_opened)

    def test_error_in_the_run_still_stops_the_camera(self):
        code, vision, _, _, output = self.run_main(fail_on_bus=True)
        self.assertEqual(code, 1)
        self.assertIn("no I2C bus", output)
        self.assertFalse(vision.running())  # the fake runner sleeps 60 s unless stopped

    def test_max_seconds_ends_the_run_and_the_video(self):
        started = time.monotonic()
        code, vision, fakes, _, output = self.run_main(extra=("--max-seconds", "0.5"))
        self.assertEqual(code, 0, output)
        self.assertAlmostEqual(fakes.until - started, 0.5, delta=0.5)
        self.assertRegex(output, r"Time limit of \d+ s reached")
        self.assertFalse(vision.running())

    def test_max_seconds_must_be_positive(self):
        for value in ("0", "-5", "nan"):
            with self.subTest(value=value), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                controlsd.main(["--params", "x.json", "--max-seconds", value])

    def test_no_vision_option(self):
        code, vision, fakes, _, output = self.run_main(extra=("--no-vision",))
        self.assertEqual(code, 0, output)
        self.assertIsNone(vision)
        self.assertFalse(fakes.vision_running_during_run)

    def test_statues_only_option(self):
        code, vision, _, log, output = self.run_main(extra=("--vision-no-hoop",))
        self.assertEqual(code, 0, output)
        args = json.loads(Path(vision.paths["log"] + ".args").read_text())
        self.assertNotIn("--hoop", args)





class FollowDetachedStartTest(unittest.TestCase):
    """The --detach command stays in the terminal until the camera is ready and the countdown has started."""

    class Process:
        def __init__(self, code=None):
            self.code = code

        def poll(self):
            return self.code

    def follow(self, lines, code=None, timeout=5.0):
        with tempfile.TemporaryDirectory() as directory:
            out = os.path.join(directory, "run.out")
            Path(out).write_text("old run\n" + "".join(line + "\n" for line in lines))
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                result = controlsd.follow(out, self.Process(code), poll_s=0, start=len("old run\n"),
                                          ready=controlsd.READY, timeout=timeout)
            return result, printed.getvalue()

    def test_returns_once_ready_and_shows_the_countdown(self):
        result, printed = self.follow(["Waiting for the camera and its model, up to 300 s",
                                       "Camera ready: frames with model output are being recorded.",
                                       "Countdown started: put the vehicle in the water now. The run starts in 10 s.",
                                       "Ready in sequence mode.", "later line"])
        self.assertIsNone(result)
        self.assertIn("Countdown started: put the vehicle in the water now", printed)
        self.assertIn(">>> CAMERA RECORDING: put the vehicle in the water now", printed)
        self.assertNotIn("old run", printed)
        self.assertNotIn("later line", printed)

    def test_reports_a_run_that_ended_before_it_started(self):
        result, printed = self.follow(["controlsd error: camera not ready"], code=1)
        self.assertEqual(result, 1)
        self.assertIn("camera not ready", printed)

    def test_timeout_only_stops_watching(self):
        result, printed = self.follow(["Waiting for the camera"], timeout=-1)
        self.assertIsNone(result)
        self.assertIn("the run goes on", printed)


if __name__ == "__main__":
    unittest.main()
