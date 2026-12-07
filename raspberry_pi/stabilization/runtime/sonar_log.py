"""Read the three ultrasonic sensors through the ESP32 and log every reading. Thrusters stay off.

    python3 -m raspberry_pi.stabilization.runtime.sonar_log [--seconds 120] [--detach] [--quiet]

Each reading goes to logs/sonar-<time>.jsonl under its ESP32 sensor number
(1-3), with its state (valid, no echo, no reply), millimetres, age and
sequence number. It also logs how many readings the Pi missed, how many
status blocks were corrupt, and how long each sensor went without a reading.

Use it on the dock to see which sensor is which: it prints each sensor's
latest reading twice a second, so a hand held 20 cm in front of a sensor
shows on one line. Use it in the tank to see how the sensors behave with
no thruster noise: --detach keeps it running after the Wi-Fi drops.
Afterwards:

    python3 -m raspberry_pi.stabilization.runtime.sequence_report logs/sonar-<time>.jsonl

It sends zero PWM every 50 ms, which keeps the ESP32 watchdog fed and the
thrusters stopped. Close controlsd and the motor GUI first: only one program
can own the ESP32 link.
"""

import argparse
import json
import os
import subprocess
import sys
import time

from .hal import SONAR_STATES, Esp32Link

PERIOD_S = 0.05
PRINT_EVERY_S = 0.5


def detach(argv, log):
    out = os.path.splitext(log)[0] + ".out"
    command = [sys.executable, "-u", "-m", "raspberry_pi.stabilization.runtime.sonar_log"]
    command += [a for a in argv if a not in ("--detach", "--quiet")] + ["--quiet"]
    if "--log" not in argv:
        command += ["--log", log]
    with open(out, "a") as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   start_new_session=True)
    print(f"Logging the sonars in the background, process {process.pid}.")
    print(f"Log: {log}")
    print(f"Stop it early with: kill -INT {process.pid}")
    return 0


def live_line(now, latest, counts, started):
    parts = []
    for sensor in range(1, 4):
        reading = latest.get(sensor)
        if reading is None:
            parts.append(f"S{sensor}: nothing yet")
            continue
        at, state, mm = reading
        text = f"{mm / 10:6.1f} cm" if state == 1 else f"{SONAR_STATES.get(state, state):>9}"
        parts.append(f"S{sensor}: {text} {now - at:4.1f}s ago, {counts[sensor] / max(now - started, 1e-6):.1f}/s")
    return " | ".join(parts)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, help="stop after this long (default: until Ctrl-C)")
    parser.add_argument("--log", help="log file (default logs/sonar-<time>.jsonl)")
    parser.add_argument("--detach", action="store_true", help="keep running after ssh or Wi-Fi drops")
    parser.add_argument("--quiet", action="store_true", help="no live lines, log only")
    parser.add_argument("--bus", type=int, default=1)
    args = parser.parse_args(argv)
    if args.log is None:
        os.makedirs("logs", exist_ok=True)
        args.log = time.strftime("logs/sonar-%Y%m%d-%H%M%S.jsonl")
    if args.detach:
        return detach(argv, args.log)

    from smbus2 import SMBus, i2c_msg

    from ... import motor_control as mc

    import signal

    def stop_on_term(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_on_term)
    print(f"Logging to {args.log}. Thrusters held at zero. Ctrl-C to stop.", flush=True)
    latest, counts = {}, {1: 0, 2: 0, 3: 0}
    with SMBus(args.bus) as bus, open(args.log, "a", buffering=1 << 16) as log:
        link = Esp32Link(bus, i2c_msg, mc.I2C_ADDRESS, mc.DEFAULT_PWM_MAP)
        started = next_step = next_print = next_flush = time.monotonic()
        stop_at = None if args.seconds is None else started + args.seconds
        try:
            while stop_at is None or time.monotonic() < stop_at:
                now = time.monotonic()
                acked = link.transact([0] * 6) is not None
                raw = link.sonar.take_raw()
                for sensor, state, mm, _age, _sequence in raw:
                    latest[sensor] = (now, state, mm)
                    counts[sensor] += 1
                log.write(json.dumps(dict(t=round(now - started, 3), mode="LOG", link_ok=acked,
                                          firmware_status=link.version, sonar_raw=raw,
                                          sonar_counts=link.sonar.counts)) + "\n")
                if now >= next_flush:
                    next_flush = now + 1.0
                    log.flush()
                if not args.quiet and now >= next_print:
                    next_print = now + PRINT_EVERY_S
                    print(live_line(now, latest, counts, started), flush=True)
                next_step += PERIOD_S
                wait = next_step - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                else:
                    next_step = time.monotonic()
        except KeyboardInterrupt:
            print()
        finally:
            link.transact([0] * 6)
    print(f"Stopped. Read it with: python3 -m raspberry_pi.stabilization.runtime.sequence_report {args.log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
