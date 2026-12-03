"""Arms a running controlsd, watches its status for a minute, stops it, and grades the run.

Start controlsd with --dry-run first, then run this on the Pi or on a laptop
on the same network:

    python3 -m raspberry_pi.stabilization.runtime.controlsd --params imu.json --mode dive \\
        --dive-output x.json --dry-run --allow-unverified --log dry.jsonl &
    python3 -m raspberry_pi.stabilization.runtime.check_dry_run

It sends `stop` at the end, which also ends controlsd. With thrusters off the
vehicle can neither level nor descend, so the mission is expected to abort
within about a minute; the loop keeps running and is still graded.
"""

import argparse
import json
import socket
import sys
import time

MAX_IMU_AGE_MS = 20.0
MAX_LINK_MISSES = 3


class Client:
    def __init__(self, host, port, connect_s=15.0):
        deadline = time.monotonic() + connect_s
        while True:
            try:
                self.conn = socket.create_connection((host, port), timeout=3)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.5)
        self.reader = self.conn.makefile("r")

    def send(self, line):
        self.conn.sendall((line + "\n").encode())
        reply = self.reader.readline()
        if not reply:
            raise ConnectionError("controlsd closed the connection")
        return reply.strip()

    def status(self):
        return json.loads(self.send("status"))

    def close(self):
        self.conn.close()


def grade(samples):
    """samples: status dicts in time order. Returns (lines, passed)."""
    lines, passed = [], True

    def check(ok, text, warn_only=False):
        nonlocal passed
        if not ok and not warn_only:
            passed = False
        lines.append(("PASS " if ok else ("WARN " if warn_only else "FAIL ")) + text)

    last = samples[-1]
    overruns = last.get("overruns", 0)
    check(overruns == 0, f"control loop overruns: {overruns} (want 0)")
    ages = [s["imu_age_ms"] for s in samples if s.get("imu_age_ms") is not None]
    worst_age = max(ages) if ages else None
    check(worst_age is not None and worst_age < MAX_IMU_AGE_MS,
          f"IMU sample age: worst {worst_age} ms (want under {MAX_IMU_AGE_MS:.0f})")
    errors = last.get("imu_errors", 0) - samples[0].get("imu_errors", 0)
    check(errors == 0, f"IMU read errors during the run: {errors}", warn_only=True)
    misses = max(s.get("link_misses", 0) for s in samples)
    check(misses < MAX_LINK_MISSES, f"ESP32 missed acknowledgements in a row: worst {misses} "
          f"(want under {MAX_LINK_MISSES})")
    firmware = last.get("firmware_status")
    check(firmware == 2, f"ESP32 status version: {firmware} (2 gives sonar timing; 1 means old firmware)",
          warn_only=firmware == 1)
    sonar = last.get("sonar_m") or [None] * 3
    seen = [any((s.get("sonar_m") or [None] * 3)[i] is not None for s in samples) for i in range(3)]
    check(all(seen), "sonar readings front, left, down: " + ", ".join(
        "none" if v is None else f"{v:.2f} m" for v in sonar)
        + ("" if all(seen) else ". The sensors read nothing in air; in the tank, check the wiring and sonar.esp32_sensor"),
        warn_only=True)
    rpy = last.get("rpy_deg")
    if rpy:
        lines.append(f"INFO attitude roll {rpy[0]:+.1f}, pitch {rpy[1]:+.1f}, yaw {rpy[2]:+.1f} deg")
    lines.append(f"INFO enclosure pressure rise {last.get('pressure_rise_hPa', 0):+.2f} hPa")
    return lines, passed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--token", help="the token controlsd was started with, if any")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--keep-running", action="store_true", help="do not send stop at the end")
    args = parser.parse_args(argv)

    try:
        client = Client(args.host, args.port)
    except OSError as error:
        print(f"Could not reach controlsd on {args.host}:{args.port}: {error}. Is it running?")
        return 1
    samples, modes = [], []
    try:
        first = client.status()
        print(f"Connected. Mode {first.get('mode')}, ESP32 status v{first.get('firmware_status')}.")
        print(client.send("arm" + (f" {args.token}" if args.token else "")))
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            status = client.status()
            samples.append(status)
            mode = (status.get("mode"), status.get("reason") or "")
            if not modes or modes[-1] != mode:
                modes.append(mode)
                print(f"  t={status.get('t')}: {mode[0]}" + (f" ({mode[1]})" if mode[1] else ""))
            time.sleep(args.interval)
        if not args.keep_running:
            client.send("stop")
    except (OSError, ValueError) as error:
        print(f"Lost controlsd: {error}")
        if not samples:
            return 1
    finally:
        client.close()

    lines, passed = grade(samples)
    print("\n" + "\n".join(lines))
    if any(m == "ABORT" for m, _ in modes):
        print("INFO the mission aborted, as expected with thrusters off; the loop kept running and is graded.")
    print("\nDry run " + ("PASSED." if passed else "FAILED."))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
