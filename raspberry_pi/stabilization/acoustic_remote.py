"""Move commands sent through the water by a piezo, and the mission that runs them.

A transmitter outside the tank sends 100-baud FSK packets through a piezo in
the water (arduino/piezo_transmitter). The motor ESP32 decodes the piezo in
the hull on IO32 (include/piezo_fsk.h, src/six_motor_i2c.cpp) and puts the
last good payload in its I2C status for the Pi (runtime/hal.PiezoTracker).

The payload is 3 bytes:

    byte 0   high 4 bits: message counter 0-15; low 4 bits: direction code
    byte 1   duration in tenths of a second, 1-255 (0.1-25.5 s)
    byte 2   thruster strength in percent PWM, 0-100

The packet on the wire is preamble 0xAA, sync 0xD3, the 3 payload bytes and
a CRC-8 of the payload (polynomial 0x07, start 0). The ESP32 checks the
CRC; `decode_payload` checks the fields again.

The transmitter sends each command a few times, because a packet can be lost
in the water. Every copy has the same counter, and the counter changes for
the next command, so the Pi runs the first copy and drops the rest.

Directions, in thrusters of the positive-force convention (T1 and T2 push
forward, T3-T5 lift, T6 pushes to starboard):

    stop       all thrusters off, cancels the running command
    forward    T1 and T2 at +y%
    back       T1 and T2 at -y%
    left       T6 at -y%
    right      T6 at +y%
    yaw_left   T1 at +y%, T2 at -y%: nose left
    yaw_right  T1 at -y%, T2 at +y%: nose right
    up, down   T3-T5 hold roll and pitch level and add y% of the largest
               vertical push (1.4 N up, 1.0 N down). Equal PWM on T3-T5
               would pitch the nose up: T3 and T4 sit in front, T5 alone
               at the back.

T1 is on the starboard side (+Y, body Y points to starboard), T2 on port.
The yaw pair follows the dof_check sequence ("T1 back and T2 forward for
nose right"). On 2026-12-08 the vehicle turned the other way with the same
PWM, so other runs pass --yaw-sign -1; the same flag, given to the mission
as yaw_sign, swaps the yaw pair here.
"""

import math

from .sequence import Sequence

# Wire format, shared with both Arduino sketches.
PREAMBLE = 0xAA
SYNC_WORD = 0xD3
PAYLOAD_BYTES = 3

DIRECTIONS = {
    0: "stop",
    1: "forward",
    2: "back",
    3: "left",
    4: "right",
    5: "up",
    6: "down",
    7: "yaw_left",
    8: "yaw_right",
}
DIRECTION_CODES = {name: code for code, name in DIRECTIONS.items()}

# Positive-force percents per unit strength, by thruster T1-T6.
HORIZONTAL = {
    "forward": {"T1": 1, "T2": 1},
    "back": {"T1": -1, "T2": -1},
    "left": {"T6": -1},
    "right": {"T6": 1},
    "yaw_left": {"T1": 1, "T2": -1},
    "yaw_right": {"T1": -1, "T2": 1},
}
YAW = ("yaw_left", "yaw_right")
# Same limits as controlsd's height hold: the vertical thrusters give about
# 1.7 N together at the 50% PWM cap, and holding level needs some of it.
MAX_LIFT_UP_N = 1.4
MAX_LIFT_DOWN_N = 1.0

MAX_SECONDS = 25.5  # byte 1 at 255


def crc8(data):
    """CRC-8, polynomial 0x07, start 0, no reflection. Matches both sketches."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


class Command:
    """One decoded move: direction name, seconds, percent and message counter."""

    __slots__ = ("direction", "seconds", "percent", "counter")

    def __init__(self, direction, seconds, percent, counter=0):
        self.direction, self.seconds, self.percent, self.counter = direction, seconds, percent, counter

    def __eq__(self, other):
        return isinstance(other, Command) and all(getattr(self, k) == getattr(other, k) for k in self.__slots__)

    def __repr__(self):
        return f"Command({self.direction!r}, {self.seconds:g} s, {self.percent:g}%, #{self.counter})"

    def line(self):
        """The command as controlsd takes it on its command queue."""
        return f"remote {self.direction} {self.seconds:g} {self.percent:g}"


def encode_payload(direction, seconds, percent, counter=0):
    """Payload bytes for a command. Raises ValueError on a field out of range."""
    if direction not in DIRECTION_CODES:
        raise ValueError(f"direction must be one of {', '.join(DIRECTION_CODES)}")
    tenths = round(float(seconds) * 10)
    if direction != "stop" and not 1 <= tenths <= 255:
        raise ValueError(f"seconds must be 0.1-{MAX_SECONDS:g}")
    if not 0 <= float(percent) <= 100:
        raise ValueError("percent must be 0-100")
    if not 0 <= int(counter) <= 15:
        raise ValueError("counter must be 0-15")
    return bytes(((int(counter) << 4) | DIRECTION_CODES[direction], max(0, min(255, tenths)), round(float(percent))))


def encode_packet(direction, seconds, percent, counter=0):
    """The whole packet as the transmitter sends it, for tests and the bench."""
    payload = encode_payload(direction, seconds, percent, counter)
    return bytes((PREAMBLE, SYNC_WORD)) + payload + bytes((crc8(payload),))


def decode_payload(payload):
    """A Command from the 3 payload bytes, or None if a field is out of range."""
    if len(payload) != PAYLOAD_BYTES:
        return None
    code, tenths, percent = payload
    direction = DIRECTIONS.get(code & 0x0F)
    if direction is None or percent > 100:
        return None
    if direction != "stop" and tenths == 0:
        return None
    return Command(direction, tenths / 10.0, float(percent), code >> 4)


WAIT_STEP = {"type": "still", "seconds": math.inf, "label": "waiting for a command"}


class AcousticRemote(Sequence):
    """Mission for controlsd: arm, settle, then run each received command and wait for the next.

    Reuses the sequence steps: a horizontal move is a manual step, up and down
    are heave steps that hold level, and between commands a still step keeps
    the thrusters off. A new command replaces the one running. Commands that
    arrive before the vehicle has settled are dropped and counted. Only a
    stale IMU or a failed ESP32 link ends the run, as in a sequence.
    """

    exit_on_done = True

    def __init__(self, stabilizer, start_delay_s=10.0, still_s=5.0, max_seconds=MAX_SECONDS, yaw_sign=1.0):
        super().__init__(stabilizer, {"name": "acoustic remote", "start_delay_s": start_delay_s,
                                      "still_s": still_s, "steps": [WAIT_STEP]})
        self.max_seconds = max_seconds
        self.yaw_sign = yaw_sign  # -1 swaps the T1/T2 yaw pair, as --yaw-sign -1 does for the other missions
        self.received = 0
        self.dropped = 0
        self.last_command = None

    def command(self, direction, seconds, percent, now):
        """Start a move now. Returns a one-line note for the console."""
        self.received += 1
        if self.step_index is None:
            self.dropped += 1
            return f"remote {direction} dropped: not running yet ({self.mode})"
        seconds = min(float(seconds), self.max_seconds)
        percent = max(0.0, min(100.0, float(percent)))
        self.last_command = (direction, seconds, percent)
        if direction == "stop":
            self.steps = [WAIT_STEP]
        else:
            self.steps = [self._move_step(direction, seconds, percent), WAIT_STEP]
        self._start_step(0, now)
        return f"remote {direction} for {seconds:g} s at {percent:g}%"

    def _move_step(self, direction, seconds, percent):
        label = f"remote {direction} {percent:g}% for {seconds:g} s"
        if direction in ("up", "down"):
            lift = percent / 100.0 * (MAX_LIFT_UP_N if direction == "up" else -MAX_LIFT_DOWN_N)
            return {"type": "heave", "seconds": seconds, "lift_N": lift, "bandwidth": 2.5,
                    "tilt_clip_deg": 19, "label": label}
        flip = self.yaw_sign if direction in YAW else 1.0
        pct = {key: sign * flip * percent for key, sign in HORIZONTAL[direction].items()}
        return {"type": "manual", "seconds": seconds, "pct": pct, "label": label}

    def log_fields(self):
        return dict(remote_received=self.received, remote_dropped=self.dropped,
                    remote_last=None if self.last_command is None else list(self.last_command))
