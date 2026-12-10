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
    RAW_KEEP = 1000  # programs that never call take_raw() keep only this many

    def __init__(self):
        self.last_sequence = [None] * 3
        self.last_v1 = [None] * 3
        # For diagnosis: every new measurement with its raw state and
        # millimetres, drained by take_raw(), and running counts per sensor.
        self.raw = []
        self.counts = dict(bad_block=[0] * 3, missed=[0] * 3, stale_polls=[0] * 3)

    def take_raw(self):
        """New measurements since the last call: [ESP32 sensor 1-3, state, mm, age s, sequence]."""
        raw, self.raw = self.raw, []
        return raw

    def update_v2(self, status, received_at, latency_s):
        new = []
        for sensor in range(3):
            block = status[14 + sensor * 6:20 + sensor * 6]
            if len(block) != 6 or block[0] != 0xD1 + sensor or block[5] != checksum(block[:5]):
                self.counts["bad_block"][sensor] += 1
                continue
            state, sequence = block[1] & 3, block[1] >> 2
            if block[4] == 255:
                # Over 2.5 s since the last measurement, or none yet: counted once per poll.
                self.counts["stale_polls"][sensor] += 1
                continue
            if sequence == self.last_sequence[sensor] or state == 0:
                continue
            if self.last_sequence[sensor] is not None:
                # The 6-bit sequence advances once per measurement or timeout.
                self.counts["missed"][sensor] += (sequence - self.last_sequence[sensor] - 1) % 64
            self.last_sequence[sensor] = sequence
            mm = int.from_bytes(block[2:4], "little")
            age = block[4] * 0.01 + latency_s
            valid = state == 1 and 20 <= mm <= 3000
            self.raw.append([sensor + 1, state, mm, round(age, 3), sequence])
            del self.raw[:-self.RAW_KEEP]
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
            self.raw.append([sensor + 1, state, mm, self.V1_AGE_S, None])
            del self.raw[:-self.RAW_KEEP]
            new.append((sensor, mm / 1000.0 if valid else None, self.V1_AGE_S))
        return new


PIEZO_STATUS_BYTES = 44  # 32-byte status + piezo command block (0xE1) + diagnostics block (0xE2)


class PiezoTracker:
    """Piezo packets from the status reply's extra blocks, for --mode remote.

    The firmware counts packets that pass its CRC and keeps the last payload.
    A new count means a new packet. The first reading only sets the count, so
    a packet from before controlsd started is not run.
    """

    def __init__(self):
        self.count = None
        self.new = []  # payloads not yet taken
        self.bad = 0  # CRC failures, as the firmware counts them (wraps at 256)
        self.peak_25k = self.peak_30k = self.threshold = None
        self.malformed = 0

    def update(self, status):
        if len(status) < PIEZO_STATUS_BYTES:
            return
        block, diag = status[32:38], status[38:44]
        if block[0] != 0xE1 or block[5] != checksum(block[:5]) or diag[0] != 0xE2 or diag[5] != checksum(diag[:5]):
            self.malformed += 1
            return
        if self.count is not None and block[1] != self.count:
            self.new.append(bytes(block[2:5]))
            del self.new[:-4]
        self.count = block[1]
        self.bad, self.peak_25k, self.peak_30k = diag[1], diag[2], diag[3]
        self.threshold = diag[4] or None  # 0: calibrating or the receiver did not start

    def take_new(self):
        new, self.new = self.new, []
        return new

    def fields(self):
        return dict(piezo_count=self.count, piezo_bad=self.bad, piezo_peak=[self.peak_25k, self.peak_30k],
                    piezo_threshold=self.threshold, piezo_malformed=self.malformed)


class Esp32Link:
    """PWM frames to the ESP32 and status replies back.

    The classic ESP32 I2C slave answers each read with the status it prepared
    at the previous read, so one read is always a read behind. `transact`
    waits through that for startup and shutdown. The control loop uses
    `send` and `poll` instead: one write and one read per step, and each read
    acknowledges whichever recent frame its status confirms, usually the one
    sent two steps earlier.

    Values are PWM magnitudes in Pi motor order; `channel_map` reorders them
    onto ESP32 channels exactly as motor_control.I2CPwm does.
    """

    KEEP_UNACKED = 8

    def __init__(self, bus, message, address=0x32, channel_map=(3, 4, 5, 0, 1, 2),
                 clock=time.monotonic, sleep=time.sleep, ack_timeout_s=0.03, piezo=False):
        if sorted(channel_map) != list(range(6)):
            raise ValueError("PWM channel map must be a permutation of 0-5")
        self.bus, self.message, self.address = bus, message, address
        self.channel_map = tuple(channel_map)
        self.clock, self.sleep = clock, sleep
        self.ack_timeout = ack_timeout_s
        self.sequence = secrets.randbits(32)
        self.sonar = SonarTracker()
        # Only remote mode reads the longer status with the piezo blocks.
        self.piezo = PiezoTracker() if piezo else None
        self.status_bytes = PIEZO_STATUS_BYTES if piezo else 32
        self.version = None
        self.misses_in_row = 0
        self.last_ack_at = None
        self.last_read_at = None
        self.unacked = []  # (token, sequence bytes, wire bytes), oldest first

    def _write(self, magnitudes):
        wire = [0] * 6
        for motor, channel in enumerate(self.channel_map):
            wire[channel] = int(magnitudes[motor])
        wire = bytes(wire)
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF
        sequence = self.sequence.to_bytes(4, "little")
        frame = bytes((0xA5, 1)) + sequence + wire
        self.bus.i2c_rdwr(self.message.write(self.address, frame + bytes((checksum(frame),))))
        return self.sequence, sequence, wire

    def _read(self):
        """One status read. Returns (status, sonar samples) or (None, None) if malformed."""
        started = self.clock()
        reply = self.message.read(self.address, self.status_bytes)
        self.bus.i2c_rdwr(reply)
        status = bytes(reply)
        received = self.clock()
        # The reply was prepared at the previous read, so it is that much older.
        prepared = self.last_read_at if self.last_read_at is not None else started
        self.last_read_at = started
        if not (len(status) >= 14 and status[0] == 0x5A and status[1] in (1, 2)
                and status[13] == checksum(status[:13])):
            return None, None
        self.version = status[1]
        if self.piezo is not None:
            self.piezo.update(status)
        if status[1] == 2:
            return status, self.sonar.update_v2(status, received, received - prepared)
        return status, self.sonar.update_v1(status, received)

    @staticmethod
    def _confirms(status, sequence, wire):
        return status[2:6] == sequence and status[6] == 0 and status[7:13] == wire

    def transact(self, magnitudes):
        """Send and wait for the acknowledgement. For startup and shutdown.

        Returns new sonar samples, or None if not acknowledged in time.
        """
        _, sequence, wire = self._write(magnitudes)
        self.unacked = []
        collected = []  # sonar readings from stale replies are still new readings
        deadline = self.clock() + self.ack_timeout
        while self.clock() < deadline:
            self.sleep(0.002)
            status, samples = self._read()
            collected.extend(samples or ())
            if status is not None and self._confirms(status, sequence, wire):
                self.misses_in_row = 0
                self.last_ack_at = self.clock()
                return collected
        self.misses_in_row += 1
        return None

    def send(self, magnitudes):
        """Send a frame without waiting. Returns its token for `poll`."""
        token, sequence, wire = self._write(magnitudes)
        self.unacked.append((token, sequence, wire))
        del self.unacked[:-self.KEEP_UNACKED]
        return token

    def poll(self):
        """Read status once. Returns (token of the newest frame it confirms or None, sonar samples or None)."""
        if not self.unacked:
            return None, []
        status, samples = self._read()
        if status is not None:
            for index in range(len(self.unacked) - 1, -1, -1):
                token, sequence, wire = self.unacked[index]
                if self._confirms(status, sequence, wire):
                    del self.unacked[:index + 1]
                    self.misses_in_row = 0
                    self.last_ack_at = self.clock()
                    return token, samples
        self.misses_in_row += 1
        return None, samples


class MotorOutput:
    """Signed percents in Pi motor order onto PWM magnitudes and DIR lines.

    Every command is clamped to `max_percent`, whatever the layer above asks.
    A direction change waits until the ESP32 has confirmed zero PWM for that
    motor, no unconfirmed frame still asks it to run, and the reversal pause
    has passed since the zero was confirmed; until then that motor gets zero.
    This repeats the controller's reversal guard in the layer that touches the
    pins, so a bug above cannot reverse a spinning motor. DIR high is forward,
    as in motor_control.py.
    """

    MAX_IN_FLIGHT = 6

    def __init__(self, link, direction_outputs, pause_s=0.5, clock=time.monotonic, max_percent=50):
        self.link = link
        self.max_percent = max_percent
        self.outputs = direction_outputs
        self.pause = pause_s
        self.clock = clock
        self.direction = [1 if out.value else -1 for out in direction_outputs]
        self.acked = [0] * 6  # last PWM the ESP32 confirmed, per motor
        self.in_flight = []  # (token, magnitudes) sent and not yet confirmed, oldest first
        self.stopped_at = [-math.inf] * 6
        self.enabled = True

    def _confirm(self, token, now):
        for index, (sent_token, magnitudes) in enumerate(self.in_flight):
            if sent_token == token:
                for i in range(6):
                    if self.acked[i] and not magnitudes[i]:
                        self.stopped_at[i] = now
                self.acked = list(magnitudes)
                del self.in_flight[:index + 1]
                return

    def running(self, i):
        """The most PWM motor i may have: confirmed, or in a frame not yet confirmed."""
        return max([self.acked[i]] + [magnitudes[i] for _, magnitudes in self.in_flight])

    def apply(self, percents, pause_override=None):
        """Returns (new sonar samples, or None for a malformed status; signed percents actually sent)."""
        now = self.clock()
        token, samples = self.link.poll()
        if token is not None:
            self._confirm(token, now)
        while len(self.in_flight) > self.MAX_IN_FLIGHT:
            # Long unconfirmed: keep counting the oldest frame as running.
            _, oldest = self.in_flight.pop(0)
            self.acked = [max(a, b) for a, b in zip(self.acked, oldest)]
        pause = list(pause_override) if pause_override else [self.pause] * 6
        magnitudes, sent = [0] * 6, [0] * 6
        for i, value in enumerate(percents):
            limit = self.max_percent
            value = int(round(max(-limit, min(limit, value)))) if self.enabled else 0
            want = (value > 0) - (value < 0)
            if want and want != self.direction[i]:
                if self.running(i) == 0 and now - self.stopped_at[i] >= pause[i]:
                    # Safe: the ESP32 has confirmed zero and nothing newer asks it to run.
                    (self.outputs[i].on if want > 0 else self.outputs[i].off)()
                    self.direction[i] = want
                else:
                    continue
            magnitudes[i] = abs(value)
            sent[i] = value
        self.in_flight.append((self.link.send(magnitudes), magnitudes))
        # Sonar readings are good in any well-formed status, confirming or not.
        return samples, sent

    def stop(self):
        """Zero every motor and wait for the ESP32 to confirm. Returns sonar samples or None."""
        self.enabled = False
        samples = self.link.transact([0] * 6)
        if samples is not None:
            self.acked = [0] * 6
            self.in_flight = []
        return samples
