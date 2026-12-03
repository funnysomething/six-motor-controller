"""Hardware access for the control loop. Nothing here sleeps for more than a few milliseconds.

One thread owns the I2C bus and the DIR lines: the IMU, the ESP32 and the
direction outputs are all called from the control loop only.
"""

import math
import secrets
import struct
import time

from ... import sen0140

SONAR_STATES = {0: "waiting", 1: "valid", 2: "no echo", 3: "no reply"}


def checksum(data):
    value = 0
    for byte in data:
        value ^= byte
    return value


class FastImu(sen0140.Sen0140):
    """Reads accelerometer and gyro on every call, the compass and barometer when asked.

    The chips are set to 100 Hz output by `Sen0140._initialize`. Data-ready
    flags are not checked: at a 100 Hz read rate a repeated sample is harmless
    and saves two bus transactions per read.
    """

    def __init__(self, bus):
        super().__init__(bus)
        for group in ("accel", "gyro"):
            self.devices[group] = self._initialize(group)
        self.optional_error = {}
        for group in ("mag", "barometer"):
            try:
                self.devices[group] = self._initialize(group)
            except OSError as error:
                self.optional_error[group] = str(error)

    def read_motion(self):
        """(gyro rad/s, accel g) in sensor axes."""
        accel_address = self.devices["accel"][0]
        gyro_address = self.devices["gyro"][0]
        accel = struct.unpack("<hhh", self._read(accel_address, 0x32, 6))
        gyro = struct.unpack(">hhh", self._read(gyro_address, 0x1D, 6))
        return ([math.radians(v / 14.375) for v in gyro], [v * 0.0039 for v in accel])

    def read_mag(self):
        """Raw counts in the sensor axes, or None when not ready or not fitted."""
        if "mag" not in self.devices:
            return None
        try:
            return self._measure("mag")
        except OSError:
            return None

    def read_pressure_hPa(self):
        if "barometer" not in self.devices:
            return None
        try:
            values = self._measure("barometer")
        except OSError:
            return None
        return None if values is None else values[1]


class SonarTracker:
    """Turns repeated status replies into new samples only.

    Status v2 carries a sequence number and an age, so a sample is new when the
    sequence changes. Status v1 has neither, so a sample counts as new when its
    value changes or 0.3 s after the last one, with an assumed age of 0.15 s.
    """

    V1_PERIOD_S = 0.3
    V1_AGE_S = 0.15

    def __init__(self):
        self.last_sequence = [None] * 3
        self.last_v1 = [None] * 3

    def update_v2(self, status, received_at, latency_s):
        new = []
        for sensor in range(3):
            block = status[14 + sensor * 6:20 + sensor * 6]
            if len(block) != 6 or block[0] != 0xD1 + sensor or block[5] != checksum(block[:5]):
                continue
            state, sequence = block[1] & 3, block[1] >> 2
            if block[4] == 255 or sequence == self.last_sequence[sensor] or state == 0:
                continue
            self.last_sequence[sensor] = sequence
            mm = int.from_bytes(block[2:4], "little")
            age = block[4] * 0.01 + latency_s
            valid = state == 1 and 20 <= mm <= 3000
            new.append((sensor, mm / 1000.0 if valid else None, age))
        return new

    def update_v1(self, status, received_at):
        new = []
        for sensor, offset, start in ((0, 14, 0), (1, 19, 19), (2, 24, 24)):
            if len(status) < offset + 5 or status[offset] != 0xD1 + sensor:
                continue
            if status[offset + 4] != checksum(status[start:offset + 4]):
                continue
            state = status[offset + 1]
            mm = int.from_bytes(status[offset + 2:offset + 4], "little")
            if state == 0:
                continue
            last = self.last_v1[sensor]
            if last is not None and last[1:] == (state, mm) and received_at - last[0] < self.V1_PERIOD_S:
                continue
            self.last_v1[sensor] = (received_at, state, mm)
            valid = state == 1 and 20 <= mm <= 3000
            new.append((sensor, mm / 1000.0 if valid else None, self.V1_AGE_S))
        return new


class Esp32Link:
    """One synchronous PWM transaction per control step, with a short ack wait.

    Values are PWM magnitudes in Pi motor order; `channel_map` reorders them
    onto ESP32 channels exactly as motor_control.I2CPwm does.
    """

    def __init__(self, bus, message, address=0x32, channel_map=(3, 4, 5, 0, 1, 2),
                 clock=time.monotonic, sleep=time.sleep, ack_timeout_s=0.03):
        if sorted(channel_map) != list(range(6)):
            raise ValueError("PWM channel map must be a permutation of 0-5")
        self.bus, self.message, self.address = bus, message, address
        self.channel_map = tuple(channel_map)
        self.clock, self.sleep = clock, sleep
        self.ack_timeout = ack_timeout_s
        self.sequence = secrets.randbits(32)
        self.sonar = SonarTracker()
        self.version = None
        self.misses_in_row = 0
        self.last_ack_at = None
        self.pending = None  # (sequence, wire) of a frame sent but not yet acknowledged

    def _wire(self, magnitudes):
        wire = [0] * 6
        for motor, channel in enumerate(self.channel_map):
            wire[channel] = int(magnitudes[motor])
        return bytes(wire)

    def _write(self, magnitudes):
        wire = self._wire(magnitudes)
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF
        sequence = self.sequence.to_bytes(4, "little")
        frame = bytes((0xA5, 1)) + sequence + wire
        self.bus.i2c_rdwr(self.message.write(self.address, frame + bytes((checksum(frame),))))
        return sequence, wire

    def _read_ack(self, sequence, wire):
        """Reads status once. Returns new sonar samples if it acknowledges this frame, else None."""
        started = self.clock()
        reply = self.message.read(self.address, 32)
        self.bus.i2c_rdwr(reply)
        status = bytes(reply)
        if not (len(status) >= 14 and status[0] == 0x5A and status[1] in (1, 2)
                and status[2:6] == sequence and status[6] == 0
                and status[7:13] == wire and status[13] == checksum(status[:13])):
            return None
        received = self.clock()
        self.version = status[1]
        self.misses_in_row = 0
        self.last_ack_at = received
        if status[1] == 2:
            return self.sonar.update_v2(status, received, received - started)
        return self.sonar.update_v1(status, received)

    def transact(self, magnitudes):
        """Send and wait for the acknowledgement. For startup and shutdown.

        Returns new sonar samples, or None if not acknowledged in time.
        """
        sequence, wire = self._write(magnitudes)
        self.pending = None
        deadline = self.clock() + self.ack_timeout
        while self.clock() < deadline:
            self.sleep(0.002)
            samples = self._read_ack(sequence, wire)
            if samples is not None:
                return samples
        self.misses_in_row += 1
        return None

    def send(self, magnitudes):
        """Send a frame without waiting. The next `poll` reads its acknowledgement.

        Waiting in the same step cost two status reads and two sleeps, about
        11 ms of the 20 ms control period. A step later the ESP32 has long
        applied the frame, so one read is enough.
        """
        self.pending = self._write(magnitudes)

    def poll(self):
        """Acknowledgement of the last `send`: new sonar samples, or None if not acknowledged."""
        if self.pending is None:
            return []
        samples = self._read_ack(*self.pending)
        self.pending = None
        if samples is None:
            self.misses_in_row += 1
        return samples


class MotorOutput:
    """Signed percents in Pi motor order onto PWM magnitudes and DIR lines.

    Every command is clamped to `max_percent`, whatever the layer above asks.
    A direction change waits until the motor's PWM is acknowledged at zero
    and has stayed there for the reversal pause; until then that motor gets
    zero. This repeats the controller's reversal guard in the layer that
    touches the pins, so a bug above cannot reverse a spinning motor.
    DIR high is forward, as in motor_control.py.
    """

    def __init__(self, link, direction_outputs, pause_s=0.5, clock=time.monotonic, max_percent=50):
        self.link = link
        self.max_percent = max_percent
        self.outputs = direction_outputs
        self.pause = pause_s
        self.clock = clock
        self.direction = [1 if out.value else -1 for out in direction_outputs]
        self.acked = [0] * 6
        self.in_flight = None  # magnitudes of the frame sent last step, not yet acknowledged
        self.stopped_at = [-math.inf] * 6
        self.enabled = True

    def apply(self, percents, pause_override=None):
        """Returns (new sonar samples or None, signed percents actually sent).

        Reads the acknowledgement of the previous step's frame first, so the
        direction decisions below use what the ESP32 has confirmed, then sends.
        """
        now = self.clock()
        samples = self.link.poll()
        if self.in_flight is not None:
            for i in range(6):
                if samples is None:
                    # The frame may have applied without its acknowledgement:
                    # assume the motor runs until a zero is acknowledged.
                    self.acked[i] = max(self.acked[i], self.in_flight[i])
                    continue
                if self.acked[i] and not self.in_flight[i]:
                    self.stopped_at[i] = now
                self.acked[i] = self.in_flight[i]
        pause = list(pause_override) if pause_override else [self.pause] * 6
        magnitudes, sent = [0] * 6, [0] * 6
        for i, value in enumerate(percents):
            limit = self.max_percent
            value = int(round(max(-limit, min(limit, value)))) if self.enabled else 0
            want = (value > 0) - (value < 0)
            if want and want != self.direction[i]:
                if self.acked[i] == 0 and now - self.stopped_at[i] >= pause[i]:
                    # Safe: the ESP32 has confirmed zero PWM for this motor.
                    (self.outputs[i].on if want > 0 else self.outputs[i].off)()
                    self.direction[i] = want
                else:
                    continue
            magnitudes[i] = abs(value)
            sent[i] = value
        self.link.send(magnitudes)
        self.in_flight = magnitudes
        return samples, sent

    def stop(self):
        """Zero every motor and wait for the ESP32 to confirm. Returns sonar samples or None."""
        self.enabled = False
        samples = self.link.transact([0] * 6)
        if samples is not None:
            self.acked = [0] * 6
            self.in_flight = None
        return samples
