"""Piezo packets from the motor ESP32 to controlsd command lines.

The motor ESP32 decodes the piezo on IO32 and puts the last good payload in
its I2C status (hal.PiezoTracker). This turns each new payload into a
"remote <direction> <seconds> <percent>" line and drops the repeat copies
the transmitter sends.
"""

import time

from ..acoustic_remote import decode_payload

# Copies of one command share a counter. The transmitter sends its copies
# within a few seconds; a copy after this long counts as a new command.
REPEAT_WINDOW_S = 5.0


class Deduplicator:
    """Passes the first copy of each command and drops the repeats the transmitter sends."""

    def __init__(self, window_s=REPEAT_WINDOW_S):
        self.window_s = window_s
        self.last = None  # (command, received_at)

    def accept(self, command, now):
        if self.last is not None:
            previous, at = self.last
            if previous == command and now - at < self.window_s:
                self.last = (command, now)
                return False
        self.last = (command, now)
        return True


class PiezoCommands:
    """Payloads in, controlsd command lines out."""

    def __init__(self, take_payloads, clock=time.monotonic, echo=print):
        self.take_payloads = take_payloads  # returns the payloads received since the last call
        self.clock = clock
        self.echo = echo
        self.dedup = Deduplicator()
        self.packets = 0
        self.repeats = 0
        self.invalid = 0

    def feed(self, payload):
        """One payload. Returns the command line, or None for a repeat or an invalid payload."""
        command = decode_payload(payload)
        if command is None:
            self.invalid += 1
            return None
        self.packets += 1
        if not self.dedup.accept(command, self.clock()):
            self.repeats += 1
            return None
        line = command.line()
        if self.echo is not None:
            self.echo(f"Piezo packet #{command.counter}: {line}", flush=True)
        return line

    def pending(self):
        lines = (self.feed(payload) for payload in self.take_payloads())
        return [line for line in lines if line is not None]
