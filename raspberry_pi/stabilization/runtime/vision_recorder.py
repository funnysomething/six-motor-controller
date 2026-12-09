"""Record the AI camera's vision during a controlsd run.

Starts raspberry_pi/run_imx500_seg.sh as its own low-priority process: the IMX500 runs the segmentation
network, the Pi runs the statue rules and hoop tracker, and the runner writes an annotated video and one JSON
line per frame next to the controlsd log. Vision never sends motor commands. controlsd waits for
wait_ready() before it arms, so a run never starts without the camera; --no-vision runs without it.
"""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ROOT / "raspberry_pi" / "run_imx500_seg.sh"
MAX_SECONDS = 3600  # the run stops the recording; this cap covers a controlsd that was killed outright


def paths_for(log_path):
    """Vision log, video and console output named after the controlsd log."""
    stem = os.path.splitext(log_path)[0]
    return dict(log=f"{stem}-vision.jsonl", video=f"{stem}-vision.mp4", out=f"{stem}-vision.out",
                raw=f"{stem}-vision-raw.mp4")


class VisionRecorder:
    def __init__(self, log_path, hoop=True, launcher=LAUNCHER, niceness=10, watch_pid=None, publish=None,
                 phase_file=None, *, focal=None, raw=False):
        self.paths = paths_for(log_path)
        self.publish = publish  # socket path for live vision, or None to record only
        self.focal = focal
        self.raw = raw  # also save the undrawn camera image, for labelling
        self.phase_file = phase_file  # controlsd's phase, drawn on the video, or None
        self.hoop, self.launcher, self.niceness = hoop, Path(launcher), niceness
        self.watch_pid = os.getpid() if watch_pid is None else watch_pid
        self.process = None

    def command(self):
        command = ["nice", "-n", str(self.niceness), str(self.launcher), "--log", self.paths["log"],
                   "--video", self.paths["video"], "--seconds", str(MAX_SECONDS), "--watch-pid", str(self.watch_pid)]
        command += ["--publish", self.publish] if self.publish else []
        command += ["--phase-file", self.phase_file] if self.phase_file else []
        command += ["--focal", str(self.focal)] if self.focal is not None else []
        command += ["--raw-video", self.paths["raw"]] if self.raw else []
        return command + (["--hoop"] if self.hoop else [])

    def start(self):
        """Start recording; returns self, or None (with the reason printed) when it cannot start."""
        if not self.launcher.is_file():
            print(f"Vision not recorded: {self.launcher} not found", file=sys.stderr)
            return None
        for path in (self.paths["log"], self.paths["video"]) + ((self.paths["raw"],) if self.raw else ()):
            if os.path.exists(path):
                print(f"Vision not recorded: {path} already exists", file=sys.stderr)
                return None
        os.makedirs(os.path.dirname(self.paths["out"]) or ".", exist_ok=True)
        try:
            with open(self.paths["out"], "a") as out:
                # Its own session: Ctrl-C on the terminal reaches controlsd, which then stops the recording
                # once the thrusters are off, so the video is always closed properly.
                self.process = subprocess.Popen(self.command(), stdout=out, stderr=subprocess.STDOUT,
                                                stdin=subprocess.DEVNULL, cwd=str(ROOT), start_new_session=True)
        except OSError as error:
            print(f"Vision not recorded: {error}", file=sys.stderr)
            return None
        print(f"Recording vision (process {self.process.pid}): video {self.paths['video']}, "
              f"log {self.paths['log']}, output {self.paths['out']}", flush=True)
        return self

    def ready(self):
        """True once the log has a frame with the IMX500 network's output: camera and model both working."""
        try:
            with open(self.paths["log"], "rb") as log:
                return b'"network_output": true' in log.read(1 << 20)
        except OSError:
            return False

    def wait_ready(self, timeout, poll=0.25, clock=time.monotonic, sleep=time.sleep, progress=None):
        """Wait for ready(). Returns (True, "") or (False, why): the runner ended, or `timeout` seconds passed."""
        started = next_note = clock()
        while True:
            if self.ready():
                return True, ""
            if not self.running():
                code = None if self.process is None else self.process.returncode
                return False, f"the vision runner ended (code {code}); see {self.paths['out']}"
            now = clock()
            if now - started >= timeout:
                return False, f"no camera frame with model output after {timeout:.0f} s; see {self.paths['out']}"
            if progress is not None and now >= next_note:
                progress(now - started)
                next_note = now + 10
            sleep(poll)

    def running(self):
        return self.process is not None and self.process.poll() is None

    def stop(self, timeout=20.0):
        """Ask the runner to finish the video, then make sure it has ended. Returns its exit code."""
        if self.process is None:
            return None
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)  # the runner closes the camera and the video on Ctrl-C
            try:
                self.process.wait(timeout)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        code = self.process.returncode
        if code not in (0, 130):
            print(f"Vision runner ended with code {code}; see {self.paths['out']}", file=sys.stderr)
        elif os.path.exists(self.paths["video"]):
            print(f"Vision video: {self.paths['video']}")
        return code
