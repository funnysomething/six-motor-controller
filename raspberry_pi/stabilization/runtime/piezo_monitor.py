"""Show what the motor ESP32 hears on the piezo, for bring-up. Sends no motor command.

    python3 -m raspberry_pi.stabilization.runtime.piezo_monitor

Prints once a second: packets that passed the CRC, CRC failures, the peak
25 kHz and 30 kHz amplitude in ADC counts, and the detection threshold. Each
new packet prints as the command it decodes to. Stop it with Ctrl-C. Do not
run it while controlsd runs: both would read the same I2C status.
"""

import argparse
import time

from ..acoustic_remote import decode_payload
from .hal import PIEZO_STATUS_BYTES, PiezoTracker


def describe(tracker):
    if tracker.count is None:
        return "no piezo blocks: flash src/six_motor_i2c.cpp with the piezo receiver"
    threshold = "calibrating or not started" if tracker.threshold is None else f"{tracker.threshold}"
    return (f"packets {tracker.count} (wraps at 256) | CRC fail {tracker.bad} | "
            f"peak 25k {tracker.peak_25k} 30k {tracker.peak_30k} counts (255 = 255 or more) | "
            f"threshold {threshold}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bus", type=int, default=1)
    parser.add_argument("--address", type=lambda v: int(v, 0), default=0x32)
    args = parser.parse_args(argv)
    from smbus2 import SMBus, i2c_msg

    tracker = PiezoTracker()
    next_line = 0.0
    with SMBus(args.bus) as bus:
        try:
            while True:
                reply = i2c_msg.read(args.address, PIEZO_STATUS_BYTES)
                try:
                    bus.i2c_rdwr(reply)
                    tracker.update(bytes(reply))
                except OSError as error:
                    print(f"I2C read failed: {error}")
                for payload in tracker.take_new():
                    command = decode_payload(payload)
                    print(f"packet {payload.hex(' ')}: {command.line() if command else 'invalid fields'}")
                if time.monotonic() >= next_line:
                    next_line = time.monotonic() + 1.0
                    print(describe(tracker), flush=True)
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
