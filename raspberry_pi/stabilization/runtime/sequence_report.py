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

Then the sonar, by ESP32 sensor number 1-3, from the raw readings every run
logs: readings per second, share valid, no echo and no reply, range, noise,
age, the longest gap and each dropout (over 1 s with no valid reading), and
whether running thrusters cut the valid share. Manual steps with an "id"
(forward, back, starboard, port, up, down, as in sonar_check.json) give the
range change of each sensor, and from those which sensor faces front, left
and down.

A logs/sonar-*.jsonl file from sonar_log gets the sonar part only.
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

def kick_windows(step, lead_s=0.6):
    """(start, end, setpoints) per kick; the window includes the all-zero lead."""
    return [(float(k["at"]), float(k["at"]) + lead_s + float(k.get("seconds", 0.5)), k.get("N") or k.get("pct", {}))
            for k in step.get("kicks", [])]


def kick_axis(pct):
    """Roll (0) or pitch (1): the axis a kick's percents or newtons tip it about."""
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


def tilt_report(rows, step, max_percent, lead_s=0.6):
    t, rpy, gyro, sent = arrays(rows)
    rel = t - t[0]
    step_end = float(step["seconds"])
    windows = kick_windows(step, lead_s)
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
    if "N" in step:
        return dict(pct=f"{step['N']} N", accel=slopes, per_pct=None)
    pct = step.get("pct", {})
    if len(pct) != 1:
        return dict(pct=f"{pct} %", accel=slopes, per_pct=None)
    (thruster, percent), = pct.items()
    return dict(pct=f"{pct} %", thruster=thruster, percent=float(percent), accel=slopes,
                per_pct=[s / float(percent) for s in slopes] if percent else None)


# Turn pushes: gyro axis (roll, pitch, yaw) and the sign it should turn. Body axes are
# x forward, y starboard, z down: positive roll puts starboard down, positive pitch
# raises the nose, positive yaw turns the nose to starboard.
TURN_EXPECT = {"roll_starboard": (0, +1), "roll_port": (0, -1), "pitch_up": (1, +1),
               "pitch_down": (1, -1), "yaw_right": (2, +1), "yaw_left": (2, -1)}
TURN_MIN_DPS = 3.0  # a turn rate change smaller than this does not show the push worked


def turn_report(rows, steps, say):
    """For each turn push, the change in turn rate on its axis and whether it went the right way."""
    t, _, gyro, _ = arrays(rows)
    step_of = np.array([-1 if row.get("step") is None else row["step"] for row in rows])
    lines = []
    for index, step in enumerate(steps):
        move = step.get("id")
        if move not in TURN_EXPECT or not (step_of == index).any():
            continue
        axis, sign = TURN_EXPECT[move]
        start = t[step_of == index][0]
        end = start + float(step["seconds"])
        before = (t >= start - 1.0) & (t < start)
        during = (t >= start + 0.5 * (end - start)) & (t < end + 0.5)
        rate = gyro[:, axis]
        if not before.any() or not during.any():
            lines.append(f"  {move:<15} not enough log")
            continue
        change = float(np.nanmean(rate[during]) - np.nanmean(rate[before]))
        if abs(change) < TURN_MIN_DPS:
            verdict = "too small to tell"
        else:
            verdict = "right way" if change * sign > 0 else "WRONG WAY"
        lines.append(f"  {move:<15} {('roll', 'pitch', 'yaw')[axis]} rate {change:+6.1f} deg/s: {verdict}")
    if lines:
        say("\nTurn pushes: change in turn rate from before the push to its second half")
        for line in lines:
            say(line)
        if any("WRONG" in line for line in lines):
            say("A push that turned the wrong way means a thruster's polarity or position in the "
                "parameters is wrong, or the IMU axes are mapped wrong. Spin that thruster alone with "
                "motor_control.py and check before a closed-loop run.")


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


# Sonar -------------------------------------------------------------------------

SONAR_STATE_NAMES = {1: "valid", 2: "no echo", 3: "no reply"}
DROPOUT_S = 1.0  # a sensor reads every 0.3 s; over this with no valid reading is a dropout
ROLES = ("front", "left", "down")
# What each push should do to each role's range: +1 longer, -1 shorter.
ID_EXPECT = {"forward": ("front", -1), "back": ("front", +1), "starboard": ("left", +1),
             "port": ("left", -1), "up": ("down", +1), "down": ("down", -1)}
ID_MIN_MM = 20.0  # a change smaller than this does not identify a sensor


def sonar_readings(rows, steps=None):
    """{ESP32 sensor 1-3: list of (time measured, state, mm, row)}."""
    readings = {1: [], 2: [], 3: []}
    for row in rows:
        for sensor, state, mm, age, _sequence in row.get("sonar_raw") or ():
            readings.setdefault(sensor, []).append((row["t"] - age, state, mm, row))
    return readings


def thrusters_on(row):
    return any(abs(v) > 0.5 for v in row.get("thruster_sent_pct") or ())


def gaps(times):
    return np.diff(np.asarray(times, dtype=float)) if len(times) > 1 else np.array([])


def sonar_sensor_report(sensor, readings, duration, end_t=None,
                        quiet_modes=("STILL", "LOG", "SURFACE_CAL", "START_DELAY")):
    states = [r[1] for r in readings]
    valid = [r for r in readings if r[1] == 1]
    report = dict(sensor=sensor, count=len(readings), rate=len(readings) / duration if duration > 0 else 0.0,
                  shares={name: states.count(code) / len(states) if states else 0.0
                          for code, name in SONAR_STATE_NAMES.items()})
    report["gap_all"] = gaps([r[0] for r in readings])
    valid_t = [r[0] for r in valid]
    valid_gaps = gaps(valid_t)
    report["dropouts"] = sorted(((float(g), valid_t[i], valid[i][3].get("mode", "?"))
                                 for i, g in enumerate(valid_gaps) if g > DROPOUT_S), reverse=True)
    end = end_t if end_t is not None else (readings[-1][0] if readings else None)
    if readings and end is not None:
        last = valid_t[-1] if valid_t else readings[0][0]
        if end - last > DROPOUT_S:
            # No valid reading from here to the end of the log.
            report["dropouts"].insert(0, (float(end - last), last, "to the end"))
    mm = np.array([r[2] for r in valid], dtype=float)
    report["mm"] = mm
    quiet = [r for r in valid if r[3].get("mode") in quiet_modes and not thrusters_on(r[3])]
    if len(quiet) > 3:
        diffs = np.abs(np.diff([r[2] for r in quiet]))
        report["noise_mm"] = float(np.median(diffs))
        report["quiet_median_mm"] = float(np.median([r[2] for r in quiet]))
    else:
        report["noise_mm"] = report["quiet_median_mm"] = math.nan
    report["age_s"] = float(np.median([r[3]["t"] - r[0] for r in readings])) if readings else math.nan
    for label, pick in (("off", lambda r: not thrusters_on(r[3])), ("on", lambda r: thrusters_on(r[3]))):
        group = [r for r in readings if pick(r)]
        report[f"valid_{label}"] = (sum(1 for r in group if r[1] == 1) / len(group)) if group else math.nan
        report[f"count_{label}"] = len(group)
    return report


def identify(readings, rows, steps):
    """Mean range change of each sensor for each id push, the best role for each sensor, the score
    behind it and how many times each push ran."""
    starts = {}
    for row in rows:
        index = row.get("step")
        if index is not None and index not in starts:
            starts[index] = row["t"]
    found = {}
    for index, step in enumerate(steps or ()):
        move = step.get("id")
        if move not in ID_EXPECT or index not in starts:
            continue
        start, end = starts[index], starts[index] + float(step["seconds"])
        for sensor, items in readings.items():
            valid = [(t, mm) for t, state, mm, _ in items if state == 1]
            before = [mm for t, mm in valid if start - 2.0 <= t < start]
            after = [mm for t, mm in valid if end - 0.5 <= t < end + 2.5]
            if before and after:
                found.setdefault(move, {}).setdefault(sensor, []).append(
                    float(np.median(after) - np.median(before)))
    # A move repeated in the sequence (find_down pushes up and down three times) counts as the
    # mean of its repeats; repeats[move] says how many there were.
    changes, repeats = {}, {}
    for move, by_sensor in found.items():
        changes[move] = {sensor: float(np.mean(by_sensor[sensor])) if by_sensor.get(sensor) else math.nan
                         for sensor in readings}
        repeats[move] = max(len(v) for v in by_sensor.values())
    if not changes:
        return changes, None, None, repeats
    score = {}
    for role in ROLES:
        for sensor in readings:
            total = 0.0
            for move, (expected_role, sign) in ID_EXPECT.items():
                if expected_role == role and move in changes and not math.isnan(changes[move].get(sensor, math.nan)):
                    total += sign * changes[move][sensor]
            score[role, sensor] = total
    from itertools import permutations
    sensors = sorted(readings)
    best = max(permutations(sensors, len(ROLES)),
               key=lambda p: sum(score[role, s] for role, s in zip(ROLES, p)))
    return changes, best, score, repeats


def down_report(score, pushes, say):
    """Name the down sonar from the up and down pushes, with how far ahead of the next sensor it is."""
    ranked = sorted(((score["down", s], s) for (role, s) in score if role == "down"), reverse=True)
    top, sensor = ranked[0]
    runner = ranked[1][0] if len(ranked) > 1 else 0.0
    if top < ID_MIN_MM:
        say(f"Down sonar: none found. No sensor's range moved {ID_MIN_MM / 10:g} cm the right way on the "
            "up and down pushes. Check the vehicle moved (watch it, or the depth in the log).")
        return
    ratio = top / max(abs(runner), 1.0)
    sure = "sure" if ratio >= 3 else "likely" if ratio >= 1.5 else "not sure"
    times = "over 10" if ratio > 10 else f"{ratio:.1f}"
    say(f"Down sonar: S{sensor} ({sure}: its range moved {top / 10 / pushes:.1f} cm the right way on each push, "
        f"{times} times the next sensor's {runner / 10 / pushes:.1f} cm). Use --down-sensor {sensor}, and put "
        f"{sensor} last in --sonar-map.")


def sonar_report(rows, steps, say):
    readings = sonar_readings(rows)
    if not any(readings.values()) and not any("sonar_raw" in row for row in rows):
        say("\nSonar: this log has no raw sonar readings (it was made before they were logged).")
        return None
    duration = rows[-1]["t"] - rows[0]["t"] if len(rows) > 1 else 0.0
    counts = next((row["sonar_counts"] for row in reversed(rows) if row.get("sonar_counts")), None)
    say(f"\nSonar over {duration:.0f} s, by ESP32 sensor number (the firmware asks each one every 0.3 s)")
    say(f"{'':<4}{'reads/s':>8}{'valid':>7}{'no echo':>8}{'no reply':>9}{'median':>8}{'min':>7}{'max':>7}"
        f"{'noise':>7}{'age':>6}{'longest gap':>12}{'dropouts':>9}")
    reports = []
    for sensor in sorted(readings):
        r = sonar_sensor_report(sensor, readings[sensor], duration, end_t=rows[-1]["t"])
        reports.append(r)
        mm, shares = r["mm"], r["shares"]
        longest = max([d[0] for d in r["dropouts"]] + [float(np.max(r["gap_all"])) if r["gap_all"].size else 0.0])
        say(f"S{sensor:<3}{r['rate']:>8.2f}{shares['valid']:>7.0%}{shares['no echo']:>8.0%}{shares['no reply']:>9.0%}"
            f"{fmt(float(np.median(mm)) / 10 if mm.size else math.nan):>8}"
            f"{fmt(float(np.min(mm)) / 10 if mm.size else math.nan):>7}"
            f"{fmt(float(np.max(mm)) / 10 if mm.size else math.nan):>7}"
            f"{fmt(r['noise_mm'] / 10, '.2f'):>7}{fmt(r['age_s'], '.2f'):>6}{longest:>11.1f}s{len(r['dropouts']):>9}")
    say("Ranges in cm. Noise is the median change between readings while still with the thrusters off. "
        f"A dropout is over {DROPOUT_S:g} s with no valid reading.")
    for r in reports:
        notes = []
        if r["count"] == 0:
            notes.append("no readings at all: check its power, UART wiring and that the firmware is status v2")
        elif r["shares"]["valid"] == 0:
            notes.append("never gave a valid range: " + ("no UART reply, so check TX and RX"
                                                          if r["shares"]["no reply"] > 0.5
                                                          else "no echo, so out of water, blocked, or over 3 m"))
        if not math.isnan(r["valid_on"]) and not math.isnan(r["valid_off"]) and r["count_on"] > 10:
            if r["valid_off"] - r["valid_on"] > 0.15:
                notes.append(f"valid {r['valid_off']:.0%} with thrusters off but {r['valid_on']:.0%} with them on: "
                             "thruster noise or bubbles")
        for length, at, mode in r["dropouts"][:3]:
            notes.append(f"no valid reading for {length:.1f} s from t={at:.1f} ({mode})")
        if len(r["dropouts"]) > 3:
            notes.append(f"and {len(r['dropouts']) - 3} shorter dropouts")
        if notes:
            say(f"  S{r['sensor']}: " + "; ".join(notes))
    if counts:
        say("  Firmware counters: readings the Pi missed " + str(counts.get("missed"))
            + ", corrupt blocks " + str(counts.get("bad_block"))
            + ", polls with no reading for 2.5 s " + str(counts.get("stale_polls")) + " (S1, S2, S3)")
    changes, best, score, repeats = identify(readings, rows, steps)
    if changes:
        say("\nSonar range change after each push, cm (front should shorten on forward, left lengthen on "
            "starboard, down lengthen on up and shorten on down)")
        say(f"{'push':<11}" + "".join(f"{'S' + str(s):>8}" for s in sorted(readings)))
        for move in ID_EXPECT:
            if move in changes:
                times = f" x{repeats[move]}" if repeats.get(move, 1) > 1 else ""
                say(f"{move + times:<11}" + "".join(f"{fmt(changes[move][s] / 10):>8}" for s in sorted(readings)))
        tested = {ID_EXPECT[move][0] for move in changes}
        roles = [role for role in ROLES if role in tested]
        weak = [role for role, s in zip(ROLES, best) if role in tested and score[role, s] < ID_MIN_MM]
        say("Best match: " + ", ".join(f"{role} = S{s}" for role, s in zip(ROLES, best) if role in tested))
        if "down" in tested:
            down_report(score, sum(1 for move in changes if ID_EXPECT[move][0] == "down"), say)
        if weak:
            say(f"Not sure of {', '.join(weak)}: no sensor's range moved at least {ID_MIN_MM / 10:g} cm the "
                "expected way on its pushes. A sensor that moved the opposite way may face the other side, "
                "or a thruster may push the other way. Check by hand with sonar_log on the dock.")
        elif len(roles) == len(ROLES):
            say(f"Set in imu.json and motors.json: \"sonar\": {{\"esp32_sensor\": {list(best)}}} "
                "(ESP32 sensor numbers for front, left, down)")
    return reports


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
            r = tilt_report(step_rows, step, max_percent, float(sequence.get("kick_lead_s", 0.6)))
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
        elif kind == "heave":
            _t, rpy, _gyro, sent = arrays(step_rows)
            tilt = np.hypot(rpy[:, 0], rpy[:, 1])
            say(f"{index + 1:>4}  heave   {float(step.get('lift_N', 0)):+.2f} N: tilt RMS {fmt(rms(tilt))} "
                f"max {fmt(float(np.max(tilt)))} deg, T3-T5 mean {fmt(float(np.mean(np.abs(sent[:, VERTICAL]))), '.0f')}% of full")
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
    sonar = sonar_report(rows, steps, say)
    turn_report(rows, steps, say)
    return dict(stills=stills, tilts=tilts, pulses=pulses, table=table, sonar=sonar)


def sonar_only(rows, out=sys.stdout):
    """For a sonar_log file: no steps, thrusters off throughout."""
    return sonar_report(rows, [], lambda text="": print(text, file=out))


# Tank edge runs ----------------------------------------------------------------

EDGE_LEGS = ("ACQUIRE", "DOWN", "FORWARD", "LEFT", "CORNER", "SURFACE")


def is_edges_log(rows, path=""):
    return os.path.basename(path).startswith("edges-") or any(row.get("mode") in EDGE_LEGS[1:4] for row in rows)


def edges_report(rows, out=sys.stdout):
    """Per leg of a tank edge run: time, sonar ranges at its start and end, thrust used."""
    def say(text=""):
        print(text, file=out)

    final = rows[-1]
    say(f"Tank edge run: ended in {final.get('mode', '?')}" + (f": {final.get('reason')}" if final.get("reason") else ""))
    say("\nLeg       time   front m        left m         down m         peak %  reason")
    legs, current = [], None
    for row in rows:
        mode = row.get("mode")
        if mode not in EDGE_LEGS:
            current = None
            continue
        if current is None or current["mode"] != mode:
            current = dict(mode=mode, rows=[])
            legs.append(current)
        current["rows"].append(row)

    def ranges(row):
        values = row.get("sonar_m") or [None] * 3
        return ["  -  " if v is None else f"{v:5.2f}" for v in values]

    for leg in legs:
        first, last = leg["rows"][0], leg["rows"][-1]
        peak = max(max(abs(v) for v in r.get("thruster_sent_pct") or [0]) for r in leg["rows"])
        a, b = ranges(first), ranges(last)
        say(f"{leg['mode']:<9}{last['t'] - first['t']:5.0f}s  {a[0]} > {b[0]}  {a[1]} > {b[1]}  "
            f"{a[2]} > {b[2]}  {peak:5.0f}   {first.get('reason', '')}")
    say("Ranges are each sonar's latest valid reading at the start and end of the leg.")
    corner = next((leg for leg in legs if leg["mode"] == "CORNER"), None)
    if corner and len(corner["rows"]) > 10:
        pos = np.array([r["position_m"] for r in corner["rows"]], dtype=float)
        tgt = np.array([r["target_m"] or [math.nan] * 3 for r in corner["rows"]], dtype=float)
        err = np.nanstd(pos - tgt, axis=0) * 100
        say(f"Corner hold: position spread front {err[0]:.1f}, left {err[1]:.1f}, down {err[2]:.1f} cm.")
    lost = {}
    for row in rows:
        if row.get("mode") in EDGE_LEGS[1:]:
            for axis, fix in enumerate(row.get("position_fix") or ()):
                if not fix:
                    lost[axis] = lost.get(axis, 0) + 1
    if lost:
        say("Control steps with no sonar fix on an axis (no position force there): "
            + ", ".join(f"{('front', 'left', 'down')[a]} {n * 0.02:.0f} s" for a, n in sorted(lost.items())))
    sonar_report(rows, [], say)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log", help="the logs/seq-*.jsonl file of the run")
    parser.add_argument("--sequence", help="the sequence file it ran (default: found from the log name)")
    args = parser.parse_args(argv)
    rows = read_log(args.log)
    if not rows:
        print("The log is empty.", file=sys.stderr)
        return 1
    if rows[0].get("mode") == "LOG":
        sonar_only(rows)
        return 0
    if is_edges_log(rows, args.log):
        edges_report(rows)
        return 0
    path = args.sequence or find_sequence(args.log)
    if path is None:
        print("Sequence file not found from the log name; pass --sequence. Sonar only:", file=sys.stderr)
        sonar_only(rows)
        return 0
    with open(path) as handle:
        sequence = json.load(handle)
    report(rows, sequence)
    return 0


if __name__ == "__main__":
    sys.exit(main())
