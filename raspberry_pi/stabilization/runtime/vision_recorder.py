"""Record the AI camera's vision during a controlsd run.

Starts raspberry_pi/run_imx500_seg.sh as its own low-priority process: the IMX500 runs the segmentation
network, the Pi runs the statue rules and hoop tracker, and the runner writes an annotated video and one JSON
line per frame next to the controlsd log. Vision never sends motor commands, and nothing here can stop or
slow the motor run: if the camera or the model is missing, the run goes on without video.
"""

import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ROOT / "raspberry_pi" / "run_imx500_seg.sh"
MAX_SECONDS = 3600  # the run stops the recording; this cap covers a controlsd that was killed outright


def paths_for(log_path):
    """Vision log, video and console output named after the controlsd log."""
    stem = os.path.splitext(log_path)[0]
    return dict(log=f"{stem}-vision.jsonl", video=f"{stem}-vision.mp4", out=f"{stem}-vision.out")


class VisionRecorder:
    def __init__(self, log_path, hoop=True, launcher=LAUNCHER, niceness=10, watch_pid=None, publish=None):
        self.paths = paths_for(log_path)
        self.publish = publish  # socket path for live statue tracks, or None to record only
        self.hoop, self.launcher, self.niceness = hoop, Path(launcher), niceness
        self.watch_pid = os.getpid() if watch_pid is None else watch_pid
        self.process = None

    def command(self):
        command = ["nice", "-n", str(self.niceness), str(self.launcher), "--log", self.paths["log"],
                   "--video", self.paths["video"], "--seconds", str(MAX_SECONDS), "--watch-pid", str(self.watch_pid)]
        command += ["--publish", self.publish] if self.publish else []
        return command + (["--hoop"] if self.hoop else [])

    def start(self):
        """Start recording; returns self, or None (with the reason printed) when it cannot start."""
        if not self.launcher.is_file():
            print(f"Vision not recorded: {self.launcher} not found", file=sys.stderr)
            return None
        for path in (self.paths["log"], self.paths["video"]):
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
