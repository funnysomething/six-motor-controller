"""Live vision for controlsd: the camera runner sends one datagram per frame, controlsd reads them.

A Unix datagram socket, as the design's setpoint interface planned. Neither side ever waits on the other:
the runner drops a frame when nothing is listening or the queue is full, and controlsd reads whatever has
arrived at each control step.

Each JSON datagram includes the camera frame time and statue tracks:
    {"t": <time.monotonic() of the frame>, "frame": [width, height], "network": true,
     "tracks": [{"id": 3, "label": "undecided", "box": [x0, y0, x1, y1], "clipped": ["bottom"]}]}

When available, the optional ``hoop`` object includes its own capture time, state, and fitted pose.

``hoop_target`` is this frame's 2D hoop target (underwater_vision/hoop_target.py), or null when the frame shows
no hoop. A runner too old to compute targets leaves the key out:
    "hoop_target": {"center_px": [612.0, 455.5], "source": "opening", "size": 0.52,
                    "outer_px": [...], "opening_px": [...], "parallax": [0.08, -0.02], "clipped": [], "score": 0.61}
"""

import json
import os
import socket
import tempfile


def socket_path(pid=None):
    return os.path.join(tempfile.gettempdir(), f"controlsd-vision-{os.getpid() if pid is None else pid}.sock")


def phase_path(pid=None):
    """File where controlsd writes its phase for the camera runner to draw on the video."""
    return os.path.join(tempfile.gettempdir(), f"controlsd-phase-{os.getpid() if pid is None else pid}.txt")


def write_phase(path, text):
    """Replace the phase file in one step, so the runner never reads half a line. Never raises."""
    try:
        with open(path + ".tmp", "w") as handle:
            handle.write(text)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


def read_phase(path):
    try:
        with open(path) as handle:
            return handle.read(200).strip()
    except OSError:
        return ""


def frame_message(t_mono, frame_size, tracked, network_output, hoop=None, hoop_t_mono=None, hoop_target=None,
                  with_target=False):
    """Send statue tracks, the latest hoop solver result with its own capture time, and the hoop target.

    with_target writes the hoop_target key even when it is None, so the mission can tell a frame without a
    hoop from a runner that does not compute targets.
    """
    message = dict(
        t=round(float(t_mono), 4), frame=[int(v) for v in frame_size], network=bool(network_output),
        tracks=[dict(id=int(track.id), label=str(track.label), box=[round(float(v), 1) for v in blob.box],
                     clipped=sorted(blob.clipped)) for blob, track in tracked])
    if hoop is not None:
        sample = dict(t=float(t_mono if hoop_t_mono is None else hoop_t_mono), state=hoop.state)
        if hoop.fit is not None:
            sample.update(center_m=list(map(float, hoop.fit.pose.center)),
                          axis=list(map(float, hoop.fit.pose.axis)), axis_valid=bool(hoop.fit.axis_valid))
        message["hoop"] = sample
    if with_target or hoop_target is not None:
        message["hoop_target"] = hoop_target
    return json.dumps(message, separators=(",", ":")).encode()


class Sender:
    """Runner side. send() never blocks and never raises."""

    def __init__(self, path):
        self.path = path
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket.setblocking(False)
        self.sent = self.dropped = 0

    def send(self, data):
        try:
            self.socket.sendto(data, self.path)
            self.sent += 1
        except OSError:  # nobody listening yet, queue full, or controlsd gone
            self.dropped += 1

    def close(self):
        self.socket.close()


class Inbox:
    """controlsd side: binds the socket; poll() returns the messages that arrived since the last call."""

    MAX_PER_POLL = 50

    def __init__(self, path=None):
        self.path = path or socket_path()
        if os.path.exists(self.path):
            os.unlink(self.path)  # left by a controlsd that was killed
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket.bind(self.path)
        self.socket.setblocking(False)
        self.received = self.bad = 0

    def poll(self):
        messages = []
        for _ in range(self.MAX_PER_POLL):
            try:
                data = self.socket.recv(65536)
            except (BlockingIOError, InterruptedError):
                break
            try:
                message = json.loads(data)
                float(message["t"])
                message["tracks"]
            except (ValueError, KeyError, TypeError):
                self.bad += 1
                continue
            self.received += 1
            messages.append(message)
        return messages

    def close(self):
        self.socket.close()
        try:
            os.unlink(self.path)
        except OSError:
            pass
