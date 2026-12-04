"""Readable lines for checking thruster directions by hand, live and from a log.

Each line gives roll and pitch, what the controller wants to fix, and for each
vertical thruster the way it should blow the water, the percent sent and the
DIR level on its pin. Body Z points down, so a positive force on a vertical
thruster lifts that corner of the vehicle, and the thruster blows water down.

    python3 -m raspberry_pi.stabilization.runtime.tilt_view logs/tilt-20261204-161500.jsonl
    python3 -m raspberry_pi.stabilization.runtime.tilt_view logs/tilt-....jsonl --every 0.25 --all

Without --all it prints HOLD steps only.
"""

import argparse
import json
import sys

VERTICAL = (2, 3, 4)  # T3, T4, T5
CORNER = {2: "front starboard", 3: "front port", 4: "aft"}
MIN_FORCE_N = 0.02


def fix_text(roll_deg, pitch_deg, deadband_deg=2.0):
    parts = []
    if pitch_deg > deadband_deg:
        parts.append("nose up: push front down, back up")
    elif pitch_deg < -deadband_deg:
        parts.append("nose down: push front up, back down")
    if roll_deg > deadband_deg:
        parts.append("starboard low: push starboard up, port down")
    elif roll_deg < -deadband_deg:
        parts.append("port low: push port up, starboard down")
    return "; ".join(parts) or "level: no push"


def thruster_text(index, force, sent_pct, dir_level):
    if force is None:
        want = "not logged"
    elif abs(force) < MIN_FORCE_N:
        want = "off"
    elif force > 0:
        want = "lift, water DOWN"
    else:
        want = "push down, water UP"
    level = "?" if dir_level is None else ("H" if dir_level else "L")
    return f"T{index + 1} {want:<19} {sent_pct:+4.0f}% DIR {level}"


def line(record, pi_motor):
    roll, pitch = record["rpy_deg"][0], record["rpy_deg"][1]
    forces = record.get("forces_N") or [None] * 6
    sent = record.get("thruster_sent_pct")
    if sent is None:  # logs from before 2026-12-04 hold only the Pi-order percents
        sent = [record["pi_sent_pct"][m - 1] for m in pi_motor]
    dirs = record.get("dir_high") or [None] * 6
    parts = [f"{record['t']:9.2f} {record['mode']:<10} roll {roll:+6.1f} pitch {pitch:+6.1f}"]
    gyro = record.get("gyro_dps")
    if gyro:
        parts.append(f"turning {gyro[0]:+5.0f} {gyro[1]:+5.0f} deg/s")
    for i in VERTICAL:
        motor = pi_motor[i]
        parts.append(thruster_text(i, forces[i], sent[i], dirs[motor - 1]))
    parts.append(fix_text(roll, pitch))
    return " | ".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log")
    parser.add_argument("--every", type=float, default=0.5, help="seconds between lines (default 0.5)")
    parser.add_argument("--all", action="store_true", help="include steps outside HOLD")
    parser.add_argument("--params", default="imu.json",
                        help="motor map for logs that do not record it (default imu.json)")
    args = parser.parse_args(argv)
    pi_motor = None
    try:
        with open(args.params) as handle:
            pi_motor = json.load(handle)["motor"]["pi_motor"]
    except (OSError, KeyError, ValueError):
        pass
    last = None
    with open(args.log) as handle:
        for text in handle:
            record = json.loads(text)
            pi_motor = record.get("pi_motor") or pi_motor
            if pi_motor is None:
                print(f"No motor map in the log or in {args.params}; pass --params", file=sys.stderr)
                return 1
            if not args.all and record["mode"] != "HOLD":
                continue
            if last is not None and record["t"] - last < args.every:
                continue
            last = record["t"]
            print(line(record, pi_motor))
    return 0


if __name__ == "__main__":
    sys.exit(main())
