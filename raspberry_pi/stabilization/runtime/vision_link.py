"""Live vision for controlsd: the camera runner sends one datagram per frame, controlsd reads them.

A Unix datagram socket, as the design's setpoint interface planned. Neither side ever waits on the other:
the runner drops a frame when nothing is listening or the queue is full, and controlsd reads whatever has
arrived at each control step.

Message, JSON, at most a few hundred bytes:
    {"t": <time.monotonic() of the frame>, "frame": [width, height], "network": true,
     "tracks": [{"id": 3, "label": "undecided", "box": [x0, y0, x1, y1], "clipped": ["bottom"]}]}
"""

import json
import os
import socket
import tempfile


def socket_path(pid=None):
    return os.path.join(tempfile.gettempdir(), f"controlsd-vision-{os.getpid() if pid is None else pid}.sock")


def frame_message(t_mono, frame_size, tracked, network_output):
    """The datagram for one frame, from the runner's statue tracks: [(blob, track)]."""
    return json.dumps(dict(
        t=round(float(t_mono), 4), frame=[int(v) for v in frame_size], network=bool(network_output),
        tracks=[dict(id=int(track.id), label=str(track.label), box=[round(float(v), 1) for v in blob.box],
                     clipped=sorted(blob.clipped)) for blob, track in tracked]),
        separators=(",", ":")).encode()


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
