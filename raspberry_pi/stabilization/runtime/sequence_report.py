"""Read the log of an autonomous sequence run and print what it measured.

    python3 -m raspberry_pi.stabilization.runtime.sequence_report logs/seq-tilt_tuning-....jsonl
        [--sequence raspberry_pi/stabilization/sequences/tilt_tuning.json]

The sequence file gives each step's type and kick times. Without --sequence
it is looked up by the name in the log file name (logs/seq-<name>-<time>.jsonl)
in raspberry_pi/stabilization/sequences/.

For each step type it reports:
  still   mean roll and pitch with the thrusters off: the trim. A sub that
          rests 10 deg nose up needs that fixed with ballast, not thrust.
  tilt    how level it held (RMS and largest tilt, kicks left out), how much
          it shook (RMS roll and pitch rate), how hard T3-T5 worked (mean
          percent, share of time at the cap), and for each kick the tilt it
          reached, the time to come back within 3 deg, and the overshoot.
          Ends with the bandwidth that held it most level without shaking.
  manual  for each pulse, the roll, pitch and yaw acceleration it caused, in
          deg/s^2 per percent, and a table per thruster. Each is the slope of
          a straight-line fit to the gyro over the pulse, so the gyro bias
          does not matter.
"""

import argparse
import json
import math
import os
import re
import sys

import numpy as np

SEQUENCE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sequences")
VERTICAL = (2, 3, 4)  # T3, T4, T5
SETTLE_S = 2.0  # left out at the start of each tilt step, while it first levels
KICK_RECOVERY_S = 3.0  # left out after each kick for the held-tilt numbers
BACK_WITHIN_DEG = 3.0
STAY_S = 0.5  # how long it must stay within BACK_WITHIN_DEG to count as back
SHAKE_FACTOR = 1.5  # a bandwidth whose rate RMS is this much over the calmest is shaking


def read_log(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # the last line can be cut off when power is pulled
    return rows


def find_sequence(log_path):
    match = re.match(r"seq-(.+)-\d{8}-\d{6}", os.path.basename(log_path))
    if match is None:
        match = re.match(r"seq-(.+?)-\d", os.path.basename(log_path))
    if match is None:
        return None
    path = os.path.join(SEQUENCE_DIR, match.group(1) + ".json")
    return path if os.path.exists(path) else None


def group_steps(rows):
    """{step index: rows}, only rows logged while that step ran."""
    steps = {}
    for row in rows:
        index = row.get("step")
        if index is None or row.get("mode") in ("DONE", "ABORT"):
            continue
        steps.setdefault(index, []).append(row)
    return steps


def arrays(rows):
    t = np.array([row["t"] for row in rows], dtype=float)
    rpy = np.array([row["rpy_deg"] for row in rows], dtype=float)
    gyro = np.array([row.get("gyro_dps") or [math.nan] * 3 for row in rows], dtype=float)
    sent = np.array([row.get("thruster_sent_pct") or [0.0] * 6 for row in rows], dtype=float)
    return t, rpy, gyro, sent


def rms(values):
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.nanmean(values ** 2))) if values.size else math.nan


# Still -------------------------------------------------------------------------

def still_report(rows):
    t, rpy, gyro, _ = arrays(rows)
    roll, pitch = rpy[:, 0], rpy[:, 1]
    drift = (rpy[-1, 2] - rpy[0, 2]) / (t[-1] - t[0]) if t[-1] > t[0] else 0.0
    return dict(roll=float(np.mean(roll)), pitch=float(np.mean(pitch)),
                roll_sd=float(np.std(roll)), pitch_sd=float(np.std(pitch)), yaw_drift=float(drift))


def trim_advice(roll, pitch):
    notes = []
    if abs(pitch) >= 5:
        notes.append(f"rests {abs(pitch):.0f} deg nose {'up' if pitch > 0 else 'down'}: move weight "
                     f"{'forward' if pitch > 0 else 'aft'} or foam {'aft' if pitch > 0 else 'forward'}")
    if abs(roll) >= 5:
        notes.append(f"rests {abs(roll):.0f} deg {'starboard' if roll > 0 else 'port'} side down: move weight "
                     f"to {'port' if roll > 0 else 'starboard'}")
    return "; ".join(notes) if notes else "trim within 5 deg"


# Tilt --------------------------------------------------------------------------

def kick_windows(step):
    return [(float(k["at"]), float(k["at"]) + float(k.get("seconds", 0.5)), k.get("pct", {}))
            for k in step.get("kicks", [])]


def kick_axis(pct):
    """Roll (0) or pitch (1): the axis a kick's percents tip it about."""
    front = pct.get("T3", 0) + pct.get("T4", 0) - 2 * pct.get("T5", 0)
    side = pct.get("T3", 0) - pct.get("T4", 0)
    return 0 if abs(side) > abs(front) else 1


def kick_recovery(rel, rpy, start, end, axis, step_end):
    before = (rel >= start - 1.0) & (rel < start)
    after = (rel >= end) & (rel < min(end + KICK_RECOVERY_S + 2.0, step_end))
    if not before.any() or not after.any():
        return None
    base = float(np.mean(rpy[before, axis]))
    deviation = rpy[after, axis] - base
    times = rel[after]
    during = (rel >= start) & (rel < end)
    peak_i = int(np.argmax(np.abs(deviation)))
    peak = float(deviation[peak_i])
    if during.any():
        kicked = rpy[during, axis] - base
        if np.max(np.abs(kicked)) > abs(peak):
            peak = float(kicked[np.argmax(np.abs(kicked))])
    back = None
    inside = np.abs(deviation) <= BACK_WITHIN_DEG
    for i in range(len(times)):
        if inside[i]:
            stay = (times >= times[i]) & (times < times[i] + STAY_S)
            if inside[stay].all() and times[-1] >= times[i] + STAY_S:
                back = float(times[i] - end)
                break
    later = deviation[peak_i:]
    overshoot = float(max(0.0, -np.min(later * np.sign(peak)))) if peak else 0.0
    return dict(axis="roll" if axis == 0 else "pitch", peak=peak, back_s=back, overshoot=overshoot)


def tilt_report(rows, step, max_percent):
    t, rpy, gyro, sent = arrays(rows)
    rel = t - t[0]
    step_end = float(step["seconds"])
    windows = kick_windows(step)
    held = rel >= SETTLE_S
    for start, end, _ in windows:
        held &= ~((rel >= start) & (rel < end + KICK_RECOVERY_S))
    tilt = np.hypot(rpy[:, 0], rpy[:, 1])
    vertical = np.abs(sent[:, VERTICAL])
    cap = max_percent - 1.0
    report = dict(
        bandwidth=float(step.get("bandwidth", 2.5)),
        clip=step.get("tilt_clip_deg"),
        held_s=float(np.sum(held)) * (rel[-1] / max(len(rel) - 1, 1)),
        tilt_rms=rms(tilt[held]) if held.any() else math.nan,
        tilt_max=float(np.max(tilt[held])) if held.any() else math.nan,
        rate_rms=rms(gyro[held][:, :2]) if held.any() else math.nan,
        mean_pct=float(np.mean(vertical[held])) if held.any() else math.nan,
        at_cap=float(np.mean(vertical[held] >= cap)) if held.any() else math.nan,
        kicks=[kick_recovery(rel, rpy, start, end, kick_axis(pct), step_end)
               for start, end, pct in windows])
    return report


def recommend(tilts):
    usable = [r for r in tilts if not math.isnan(r["tilt_rms"])]
    if not usable:
        return None, "no tilt step held long enough to judge"
    calm = min(r["rate_rms"] for r in usable)
    steady = [r for r in usable if r["rate_rms"] <= SHAKE_FACTOR * calm + 1.0]
    best = min(steady, key=lambda r: r["tilt_rms"])
    why = (f"bandwidth {best['bandwidth']:g} held {best['tilt_rms']:.1f} deg RMS "
           f"with {best['rate_rms']:.1f} deg/s of shaking")
    shaky = [r["bandwidth"] for r in usable if r not in steady]
    if shaky:
        why += "; left out for shaking: " + ", ".join(f"{b:g}" for b in shaky)
    if best["at_cap"] > 0.3:
        why += (f". T3-T5 sat at the cap {best['at_cap']:.0%} of the time: the thrusters are too weak for "
                "this tilt, so fix the trim first")
    return best["bandwidth"], why


# Manual pulses -----------------------------------------------------------------

def pulse_report(rows, step):
    t, _, gyro, _ = arrays(rows)
    good = ~np.isnan(gyro).any(axis=1)
    t, gyro = t[good], gyro[good]
    if len(t) < 5:
        return None
    rel = t - t[0]
    slopes = [float(np.polyfit(rel, gyro[:, axis], 1)[0]) for axis in range(3)]
    pct = step.get("pct", {})
    if len(pct) != 1:
        return dict(pct=pct, accel=slopes, per_pct=None)
    (thruster, percent), = pct.items()
    return dict(pct=pct, thruster=thruster, percent=float(percent), accel=slopes,
                per_pct=[s / float(percent) for s in slopes] if percent else None)


def pulse_table(pulses):
    """Per thruster: mean deg/s^2 per percent, positive and negative pulses apart."""
    table = {}
    for pulse in pulses:
        if pulse is None or pulse.get("per_pct") is None:
            continue
        side = "+" if pulse["percent"] > 0 else "-"
        table.setdefault(pulse["thruster"], {}).setdefault(side, []).append(pulse["per_pct"])
    return {thruster: {side: np.mean(values, axis=0).tolist() for side, values in sides.items()}
            for thruster, sides in table.items()}


# Output ------------------------------------------------------------------------

def fmt(value, spec=".1f"):
    return "-" if value is None or (isinstance(value, float) and math.isnan(value)) else format(value, spec)


def report(rows, sequence, out=sys.stdout):
    def say(text=""):
        print(text, file=out)

    steps = sequence["steps"]
    max_percent = float(sequence.get("max_percent", rows[-1].get("max_percent", 50) if rows else 50))
    grouped = group_steps(rows)
    final = rows[-1] if rows else {}
    say(f"Sequence {sequence.get('name', '?')}: {len(steps)} steps, {len(grouped)} logged. "
        f"Ended in {final.get('mode', '?')}" + (f": {final.get('reason')}" if final.get("reason") else ""))
    settle = [row for row in rows if row.get("mode") == "SURFACE_CAL"]
    if settle:
        say(f"Settling took {settle[-1]['t'] - settle[0]['t']:.1f} s.")
    stills, tilts, pulses = [], [], []
    say("\nStep  Type    What it measured")
    for index, step in enumerate(steps):
        step_rows = grouped.get(index)
        if not step_rows or len(step_rows) < 3:
            say(f"{index + 1:>4}  {step['type']:<7} not logged")
            continue
        kind = step["type"]
        if kind == "still":
            r = still_report(step_rows)
            stills.append(r)
            say(f"{index + 1:>4}  still   roll {r['roll']:+.1f}  pitch {r['pitch']:+.1f} deg "
                f"(spread {r['roll_sd']:.1f}, {r['pitch_sd']:.1f}), yaw drift {r['yaw_drift']:+.2f} deg/s")
        elif kind == "tilt":
            r = tilt_report(step_rows, step, max_percent)
            tilts.append(r)
            say(f"{index + 1:>4}  tilt    bandwidth {r['bandwidth']:g}: tilt RMS {fmt(r['tilt_rms'])} "
                f"max {fmt(r['tilt_max'])} deg, rate RMS {fmt(r['rate_rms'])} deg/s, T3-T5 mean "
                f"{fmt(r['mean_pct'], '.0f')}%, at cap {fmt(r['at_cap'] * 100 if not math.isnan(r['at_cap']) else math.nan, '.0f')}%")
            for kick in r["kicks"]:
                if kick is None:
                    say("              kick: not enough log around it")
                    continue
                back = "never in the step" if kick["back_s"] is None else f"{kick['back_s']:.1f} s"
                say(f"              {kick['axis']} kick: reached {kick['peak']:+.1f} deg, back within "
                    f"{BACK_WITHIN_DEG:g} deg after {back}, overshoot {kick['overshoot']:.1f} deg")
        else:
            r = pulse_report(step_rows, step)
            pulses.append(r)
            if r is None:
                say(f"{index + 1:>4}  manual  too few gyro samples")
                continue
            a = r["accel"]
            say(f"{index + 1:>4}  manual  {r['pct']}: roll {a[0]:+.0f}  pitch {a[1]:+.0f}  yaw {a[2]:+.0f} deg/s^2")

    if stills:
        roll = float(np.mean([s["roll"] for s in stills]))
        pitch = float(np.mean([s["pitch"] for s in stills]))
        say(f"\nResting attitude, thrusters off: roll {roll:+.1f}, pitch {pitch:+.1f} deg. "
            + trim_advice(roll, pitch) + ".")
    if tilts:
        bandwidth, why = recommend(tilts)
        say("\nBest tilt gain: " + why + ".")
        if bandwidth is not None:
            say(f"Run tilt mode with it: --attitude-bandwidth {bandwidth:g}")
    table = pulse_table(pulses)
    if table:
        say("\nThruster effect, deg/s^2 per percent (positive force: T3-T5 up, T1-T2 forward, T6 starboard)")
        say(f"{'':<4}{'pulse':<7}{'roll':>8}{'pitch':>8}{'yaw':>8}")
        for thruster in sorted(table):
            for side in ("+", "-"):
                if side in table[thruster]:
                    v = table[thruster][side]
                    say(f"{thruster:<4}{side:<7}{v[0]:>8.2f}{v[1]:>8.2f}{v[2]:>8.2f}")
        verticals = {t: table[t]["+"] for t in ("T3", "T4") if "+" in table.get(t, {})}
        if len(verticals) == 2:
            t3, t4 = abs(verticals["T3"][0]), abs(verticals["T4"][0])
            if t3 and t4:
                say(f"T4 rolls it {t4 / t3:.2f} times as hard as T3 per percent. "
                    f"A T4 thrust factor near {min(2.0, max(0.2, t4 / t3)):.2f} would match them.")
    return dict(stills=stills, tilts=tilts, pulses=pulses, table=table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", help="the logs/seq-*.jsonl file of the run")
    parser.add_argument("--sequence", help="the sequence file it ran (default: found from the log name)")
    args = parser.parse_args(argv)
    path = args.sequence or find_sequence(args.log)
    if path is None:
        print("Sequence file not found from the log name; pass --sequence.", file=sys.stderr)
        return 1
    with open(path) as handle:
        sequence = json.load(handle)
    rows = read_log(args.log)
    if not rows:
        print("The log is empty.", file=sys.stderr)
        return 1
    report(rows, sequence)
    return 0


if __name__ == "__main__":
    sys.exit(main())
