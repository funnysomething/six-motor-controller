"""IMU bench calibration: gyro bias, accelerometer bias and scale, mounting rotation.

Run this on land with the IMU mounted in the vehicle, once, and again after
the IMU is moved. The vehicle can be held by hand: each capture waits until
it has been steady for 2 s. When every check passes, it replaces the `imu`
section of the parameters file in place. A failed run writes nothing:

    python -m raspberry_pi.stabilization.calibrate_imu --params vehicle.json

Steps, each started with Enter:
  1. Still: gyro bias. The vehicle measures it again at the surface before every run.
  2. Six poses, roughly along each direction: accelerometer bias and scale.
     The fit does not need the poses to be exact.
  3. Level, three times: the vehicle's level. This one matters: the controller
     holds whatever is captured here as level. Check it with a bubble level or
     a phone level app on a flat part of the frame.
  4. A pitch-up turn of about 90 degrees: checks the gyro's axes and scale
     against the angle the accelerometer sees.

The compass is not calibrated here. The controller does not trust it
(`mag_trusted` is false), because thrusters disturb it at close range.
"""

import argparse
import copy
import math
import sys
import time

import numpy as np

from . import params as P
from .calibration import imu as fit

POSES = (
    "level, upright, as it floats",
    "upside down",
    "nose pointing straight up",
    "nose pointing straight down",
    "lying on its starboard (right) side",
    "lying on its port (left) side",
)
RATE_HZ = 100
STEADY_S = 2.0  # each capture is the first window this long that is steady
GYRO_STEADY_S = 5.0
MAX_WAIT_S = 20.0
STEADY_GYRO_STD = 0.035  # rad/s, 2 deg/s: a firm hand-hold passes, a moving vehicle does not
LEVEL_HOLDS = 3
MAX_LEVEL_SPREAD_DEG = 1.5
MAX_POSE_ERROR = 0.03  # g
TURN_S = 8.0
MIN_TURN_DEG = 45.0
MAX_GYRO_SCALE_ERROR = 0.1
MAX_TURN_AXIS_ERROR_DEG = 25.0
MAX_LEVEL_CHANGE_DEG = 0.5


def paced(read_motion, sleep, clock, rate_hz=RATE_HZ):
    """Yields (time, gyro, accel) about `rate_hz` times a second.

    Reads are paced on the clock, not by a fixed sleep after each read: the
    I2C reads themselves take a few milliseconds, which a fixed sleep would
    add to every period. Each sample carries its own time for integration.
    """
    period = 1.0 / rate_hz
    due = clock()
    while True:
        wait = due - clock()
        if wait > 0:
            sleep(wait)
        g, a = read_motion()
        now = clock()
        yield now, g, a
        due += period
        if now - due > 5 * period:  # fell far behind: do not try to catch up
            due = now + period


def collect(read_motion, seconds, sleep=time.sleep, clock=time.monotonic, rate_hz=RATE_HZ):
    """(times, gyro, accel) for `seconds` of samples."""
    times, gyro, accel = [], [], []
    start = None
    for t, g, a in paced(read_motion, sleep, clock, rate_hz):
        start = t if start is None else start
        if t - start >= seconds:
            break
        times.append(t)
        gyro.append(g)
        accel.append(a)
    return np.array(times), np.array(gyro, dtype=float), np.array(accel, dtype=float)


def collect_steady(read_motion, seconds=STEADY_S, sleep=time.sleep, clock=time.monotonic, rate_hz=RATE_HZ,
                   max_wait_s=MAX_WAIT_S, max_std=STEADY_GYRO_STD):
    """The first window of `seconds` whose gyro stays steady.

    Returns (gyro, accel, steady). If no window is steady within `max_wait_s`,
    returns the steadiest one with steady False.
    """
    times, gyro, accel = [], [], []
    best, best_std = None, math.inf
    for t, g, a in paced(read_motion, sleep, clock, rate_hz):
        times.append(t)
        gyro.append(g)
        accel.append(a)
        if t - times[0] >= max_wait_s:
            break
        if t - times[0] < seconds or len(times) % 10:
            continue
        first = int(np.searchsorted(times, t - seconds))
        window = slice(first, len(times))
        std = float(np.max(np.std(gyro[window], axis=0)))
        if std < best_std:
            best, best_std = window, std
        if std < max_std:
            break
    if best is None:
        best = slice(0, len(gyro))
    return np.array(gyro[best], dtype=float), np.array(accel[best], dtype=float), best_std < max_std


def turn_check(times, gyro, bias, R):
    """Integrated turn in vehicle axes, using each sample's own time step.

    A nose-up turn reads about +90 deg about +Y. Returns (angle, size in
    degrees, degrees away from the pitch axis, sample rate in Hz).
    """
    times = np.asarray(times, dtype=float)
    dt = np.diff(times, prepend=times[0] - np.median(np.diff(times)))
    angle = (R @ (gyro - bias).T) @ dt
    size = math.degrees(np.linalg.norm(angle))
    rate = (len(times) - 1) / (times[-1] - times[0])
    if size < 1e-6:
        return angle, size, 180.0, rate
    off_axis = math.degrees(math.acos(max(-1.0, min(1.0, angle[1] / np.linalg.norm(angle)))))
    return angle, size, off_axis, rate


def angle_deg(a, b):
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def calibrate(read_motion, wait, say=print, sleep=time.sleep, clock=time.monotonic):
    """Runs the steps. Returns (imu section, list of problems)."""
    problems = []

    def steady(label, seconds=STEADY_S):
        gyro, accel, ok = collect_steady(read_motion, seconds, sleep, clock)
        say(f"  {label}: captured" + ("" if ok else " (never steady; using the steadiest part)"))
        if not ok:
            problems.append(f"{label}: the vehicle was not held steady; repeat with a firmer hold")
        return gyro, accel

    wait("Step 1: hold the vehicle still, or set it down. Press Enter, then keep still until it says captured.")
    gyro, _ = steady("gyro", GYRO_STEADY_S)
    bias, noise = fit.fit_gyro_bias(gyro)
    say(f"  gyro bias {np.degrees(bias).round(2)} deg/s, noise {np.degrees(noise).round(3)} deg/s")

    means = []
    for number, pose in enumerate(POSES, 1):
        wait(f"Step 2.{number}: hold the vehicle {pose}. Within about 10 degrees is enough. "
             "Press Enter, then hold still until it says captured.")
        means.append(steady(f"pose {number}")[1].mean(axis=0))
    try:
        accel_bias, accel_scale, pose_error = fit.fit_accel_poses(means)
    except ValueError as error:
        return None, problems + [f"six poses: {error}"]
    say(f"  accel bias {accel_bias.round(4)} g, scale {accel_scale.round(4)}, worst pose error {pose_error:.3f} g")
    if pose_error > MAX_POSE_ERROR:
        problems.append(f"pose error {pose_error:.3f} g is over {MAX_POSE_ERROR} g; repeat with steadier holds")

    def corrected(accel):
        return (accel.mean(axis=0) - accel_bias) / accel_scale

    levels = []
    for hold in range(1, LEVEL_HOLDS + 1):
        wait(f"Step 3.{hold}: hold the vehicle level, checked with a bubble level on a flat part of the "
             "frame. Put it down or let go between holds. Press Enter, then hold still.")
        levels.append(corrected(steady(f"level {hold}")[1]))
    level = np.mean([v / np.linalg.norm(v) for v in levels], axis=0)
    spread = max(angle_deg(v, level) for v in levels)
    say(f"  the level holds agree within {spread:.1f} deg")
    if spread > MAX_LEVEL_SPREAD_DEG:
        problems.append(f"the level holds differ by up to {spread:.1f} deg; the controller holds this "
                        f"as level, so repeat until they agree within {MAX_LEVEL_SPREAD_DEG} deg")
    nose_up = (means[2] - accel_bias) / accel_scale
    R = fit.fit_body_rotation(level, nose_up)
    if angle_deg(nose_up, level) < 60:
        problems.append("the nose-up pose is not near vertical; repeat step 2.3")

    wait("Step 4: hold the vehicle level. Press Enter, then within 1 s tip the nose up by about 90 deg "
         f"and hold it there until it says done ({TURN_S:.0f} s).")
    times, gyro_turn, accel_turn = collect(read_motion, TURN_S, sleep, clock)
    say("  done")
    _, size, off_axis, rate = turn_check(times, gyro_turn, bias, R)
    # The accelerometer's start and end holds give the angle actually turned,
    # so the turn need not be exactly 90 degrees, and the gyro's scale is checked.
    actual = angle_deg(corrected(accel_turn[:30]), corrected(accel_turn[-100:]))
    say(f"  gyro {size:.0f} deg, accelerometer {actual:.0f} deg, {off_axis:.0f} deg away from the pitch axis, "
        f"sampled at {rate:.0f} Hz")
    if actual < MIN_TURN_DEG:
        problems.append(f"step 4 turned {actual:.0f} deg; start level, tip the nose up about 90 deg "
                        "within 1 s and hold it until the step says done")
    elif abs(size / actual - 1) > MAX_GYRO_SCALE_ERROR:
        problems.append(f"the gyro measured {size:.0f} deg for a {actual:.0f} deg turn; check the gyro "
                        "range setting, or repeat step 4 holding still at both ends")
    elif off_axis > MAX_TURN_AXIS_ERROR_DEG:
        problems.append("the gyro's axes do not match the accelerometer's: set imu.gyro_rotation "
                        "from the board's axis markings")

    section = {
        "body_rotation": R.round(6).tolist(),
        "gyro_bias_rad_s": bias.tolist(),
        "accel_bias_g": accel_bias.tolist(),
        "accel_scale": accel_scale.tolist(),
        "verified": not problems,
    }
    return section, problems


def apply_section(params, section, max_level_change_deg=MAX_LEVEL_CHANGE_DEG):
    """Replace the imu section. Returns (new params, notes for the operator).

    The calibration dive's buoyancy offset fit is measured against the IMU's
    level. If a verified dive exists and level moves, that fit no longer
    holds, so hydro and motor lose their verified flags until the dive runs again.
    """
    new = copy.deepcopy(params)
    notes = []
    old_down = np.asarray(params["imu"]["body_rotation"], dtype=float)[2]
    new_down = np.asarray(section["body_rotation"], dtype=float)[2]
    change = angle_deg(old_down, new_down)
    if params["hydro"].get("verified") and change > max_level_change_deg:
        new["hydro"]["verified"] = False
        new["motor"]["verified"] = False
        notes.append(f"level moved {change:.1f} deg since the calibration dive, so its buoyancy fit no "
                     "longer applies: run the calibration dive again before holding")
    new["imu"].update(section)
    return new, notes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", required=True,
                        help="vehicle parameters file; its imu section is replaced in place")
    parser.add_argument("--output", help="write to this file instead, replacing it if it exists")
    parser.add_argument("--bus", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        from smbus2 import SMBus
    except ImportError:
        print("Install dependencies: sudo apt install python3-smbus2", file=sys.stderr)
        return 1
    from .runtime.hal import FastImu

    params = P.load(args.params)
    with SMBus(args.bus) as bus:
        imu = FastImu(bus)
        section, problems = calibrate(imu.read_motion, wait=input)
    if section is None or problems:
        # A failed calibration never replaces a working one.
        print("\nNothing written; the previous IMU calibration is unchanged. Problems:\n  "
              + "\n  ".join(problems))
        return 1
    output = args.output or args.params
    new, notes = apply_section(params, section)
    P.save(new, output, overwrite=True)
    print(f"\nimu verified. Updated {output}.")
    for note in notes:
        print("Note: " + note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
