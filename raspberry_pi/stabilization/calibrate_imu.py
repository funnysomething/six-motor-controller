"""IMU bench calibration: gyro bias, six-face accelerometer, mounting rotation.

Run this on land with the IMU mounted in the vehicle, once, and again after
the IMU is moved. It writes the `imu` section and marks it verified when every
check passes:

    python -m raspberry_pi.stabilization.calibrate_imu --params motors.json --output imu.json

Steps, each started with Enter:
  1. Still for 10 s: gyro bias.
  2. Six still poses of the whole vehicle, 3 s each: accelerometer bias and scale.
     The first is level and the third is nose straight up, which also gives
     the rotation from sensor axes to vehicle axes.
  3. A pitch-up turn of about 90 degrees: checks that the gyro's axes match
     the accelerometer's.

The compass is not calibrated here. The controller does not trust it
(`mag_trusted` is false), because thrusters disturb it at close range.
"""

import argparse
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
GYRO_STILL_S = 10.0
POSE_S = 3.0
TURN_S = 6.0
MAX_GYRO_NOISE = 0.02  # rad/s; more means the vehicle moved
MAX_FACE_ERROR = 0.05  # g
MAX_TURN_AXIS_ERROR_DEG = 25.0


def collect(read_motion, seconds, sleep=time.sleep, rate_hz=RATE_HZ):
    gyro, accel = [], []
    for _ in range(int(seconds * rate_hz)):
        g, a = read_motion()
        gyro.append(g)
        accel.append(a)
        sleep(1.0 / rate_hz)
    return np.array(gyro, dtype=float), np.array(accel, dtype=float)


def turn_check(gyro, bias, R, rate_hz=RATE_HZ):
    """Integrated turn in vehicle axes. A nose-up turn reads about +90 deg about +Y."""
    angle = (R @ (gyro - bias).T).sum(axis=1) / rate_hz
    size = math.degrees(np.linalg.norm(angle))
    if size < 1e-6:
        return angle, size, 180.0
    off_axis = math.degrees(math.acos(max(-1.0, min(1.0, angle[1] / np.linalg.norm(angle)))))
    return angle, size, off_axis


def calibrate(read_motion, wait, say=print, sleep=time.sleep):
    """Runs the steps. Returns (imu section, list of problems)."""
    problems = []
    wait("Step 1: set the vehicle down and do not touch it. Press Enter to start 10 s of gyro samples.")
    gyro, _ = collect(read_motion, GYRO_STILL_S, sleep)
    bias, noise = fit.fit_gyro_bias(gyro)
    say(f"  gyro bias {np.degrees(bias).round(2)} deg/s, noise {np.degrees(noise).round(3)} deg/s")
    if np.any(noise > MAX_GYRO_NOISE):
        problems.append("the gyro saw movement during step 1; keep the vehicle still")

    faces = []
    for number, pose in enumerate(POSES, 1):
        wait(f"Step 2.{number}: hold the vehicle {pose}, braced so it cannot move. Press Enter.")
        faces.append(collect(read_motion, POSE_S, sleep)[1])
    try:
        accel_bias, accel_scale, face_error = fit.fit_accel_six_face(faces)
    except ValueError as error:
        return None, problems + [f"six poses: {error}"]
    say(f"  accel bias {accel_bias.round(4)} g, scale {accel_scale.round(4)}, worst pose error {face_error:.3f} g")
    if face_error > MAX_FACE_ERROR:
        problems.append(f"pose error {face_error:.3f} g is over {MAX_FACE_ERROR} g; brace the vehicle and repeat")
    level = (faces[0].mean(axis=0) - accel_bias) / accel_scale
    nose_up = (faces[2].mean(axis=0) - accel_bias) / accel_scale
    R = fit.fit_body_rotation(level, nose_up)

    wait("Step 3: set the vehicle level. Press Enter, then within 2 s tip the nose up by about 90 deg "
         "and hold it there.")
    gyro_turn, _ = collect(read_motion, TURN_S, sleep)
    _, size, off_axis = turn_check(gyro_turn, bias, R)
    say(f"  turn {size:.0f} deg, {off_axis:.0f} deg away from the pitch axis")
    if not 60 <= size <= 120:
        problems.append(f"step 3 turned {size:.0f} deg; turn the nose up about 90 deg")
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", help="existing vehicle parameters, such as the motor map file")
    parser.add_argument("--output", required=True, help="new parameters file to write")
    parser.add_argument("--bus", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        from smbus2 import SMBus
    except ImportError:
        print("Install dependencies: sudo apt install python3-smbus2", file=sys.stderr)
        return 1
    from .runtime.hal import FastImu

    params = P.load(args.params) if args.params else P.make_params()
    with SMBus(args.bus) as bus:
        imu = FastImu(bus)
        section, problems = calibrate(imu.read_motion, wait=input)
    if section is None:
        print("\nNo file written:\n  " + "\n  ".join(problems))
        return 1
    params["imu"].update(section)
    P.save(params, args.output)
    print(f"\nWrote {args.output}.")
    if problems:
        print("imu is NOT verified, so the vehicle will not arm:\n  " + "\n  ".join(problems))
        return 1
    print("imu verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
