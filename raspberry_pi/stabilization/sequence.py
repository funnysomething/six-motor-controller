"""Autonomous test sequences: run a list of steps with no link, log, and stop.

The vehicle loses Wi-Fi in the water, so a test cannot wait for commands.
A sequence arms itself when controlsd starts, counts down while the vehicle
is put in the water, waits for it to settle and measures the gyro bias, then
runs each step on a timer and finishes with the thrusters off. Every step is
logged under its number (`step` in the log), and
`raspberry_pi.stabilization.runtime.sequence_report` reads the log afterwards.

A sequence file is JSON:

    {
      "name": "tilt_tuning",
      "start_delay_s": 10,          countdown after start, to put it in the water
      "still_s": 5,                 settle and measure gyro bias, thrusters off
      "max_percent": 80,            PWM cap for the run (optional)
      "steps": [
        {"type": "still", "seconds": 10},
        {"type": "tilt", "seconds": 20, "bandwidth": 2.5, "tilt_clip_deg": 15,
         "kicks": [{"at": 8, "seconds": 0.5, "pct": {"T3": 40, "T4": 40, "T5": -40}}]},
        {"type": "manual", "seconds": 0.6, "pct": {"T3": 40}}
      ]
    }

Step types:
  still   thrusters off; logs the resting tilt and drift.
  tilt    holds roll and pitch level. thrusters "vertical" (default, T3-T5,
          heading free) or "all" (also holds the heading it starts with).
          bandwidth sets the attitude gain (rad/s); tilt_clip_deg caps the
          tilt error the gain acts on; integral false turns the integral off;
          integral_Nm caps it. Each kick overrides the thrusters for its
          seconds, starting `at` seconds into the step, to tip the vehicle so
          the log shows how it recovers. A kick first holds every thruster at
          zero for kick_lead_s (default motor.reversal_s + 0.1): the output
          layer holds a reversing thruster at zero for motor.reversal_s, and
          a kick against the hold reverses most of them, so without the lead
          a 0.5 s kick sends little or nothing.
  manual  each thruster in pct at that percent, no control loop.
  heave   holds roll and pitch level on T3-T5, as tilt does, and adds a
          steady vertical force lift_N (newtons, positive up, -1.5 to 1.5).
          Level comes first; the lift gets what the thrusters have left.
          With "id": "up" or "down" the report uses the step to find which
          sonar faces the floor.

Manual steps and kicks take "pct" (percent PWM) or "N" (newtons), not both.
Both use each thruster's positive force: T3, T4 and T5 lift the vehicle
(water blown down), T1 and T2 push forward, T6 pushes to starboard. "N" goes
through each thruster's thrust curve, with its polarity, thrust factor and
weaker reverse, so {"T3": 0.15, "T4": 0.15, "T5": -0.3} pitches the vehicle
with no net lift. On a neutrally buoyant vehicle a net push keeps it moving,
so kicks and paired pushes should cancel in newtons. At most
control.max_active_thrusters run at once.

Only a stale IMU or a failed ESP32 link stops a sequence early; tilt never
does. Every stop turns all thrusters off.
"""

import copy
import json
import math

import numpy as np

from .control import Target, derive_gains
from .supervisor import ABORT, DISARMED, DONE, START_DELAY, SURFACE_CAL, VERTICAL_THRUSTERS

STEP_TYPES = ("still", "tilt", "manual", "heave")
STILL_GYRO_STD = 0.035  # rad/s, as the bench test: floating still passes, being handled does not
MAX_SETTLE_S = 10.0  # after this the bias is taken anyway, with a note in the log. Floating at
# the surface the vehicle bobs at 3-4 deg/s and never passes STILL_GYRO_STD (2026-12-07 log).
THRUSTER_KEYS = {f"T{i + 1}": i for i in range(6)}


def load_sequence(path):
    with open(path) as handle:
        data = json.load(handle)
    validate_sequence(data)
    return data


def validate_sequence(data):
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("a sequence needs a non-empty steps list")
    for number, step in enumerate(steps, 1):
        kind = step.get("type")
        if kind not in STEP_TYPES:
            raise ValueError(f"step {number}: type must be one of {', '.join(STEP_TYPES)}")
        if not 0 < float(step.get("seconds", 0)) <= 600:
            raise ValueError(f"step {number}: seconds must be over 0 and at most 600")
        for item in [step] + list(step.get("kicks", [])):
            if "pct" in item and "N" in item:
                raise ValueError(f"step {number}: give pct or N, not both")
            for key, value in item.get("pct", {}).items():
                if key not in THRUSTER_KEYS or not -100 <= float(value) <= 100:
                    raise ValueError(f"step {number}: pct keys are T1-T6 and values -100 to 100")
            for key, value in item.get("N", {}).items():
                if key not in THRUSTER_KEYS or not -2 <= float(value) <= 2:
                    raise ValueError(f"step {number}: N keys are T1-T6 and values -2 to 2 newtons")
        if kind == "heave" and not -1.5 <= float(step.get("lift_N", 0)) <= 1.5:
            raise ValueError(f"step {number}: lift_N must be -1.5 to 1.5 newtons")
        if step.get("thrusters", "vertical") not in ("vertical", "all"):
            raise ValueError(f"step {number}: thrusters is vertical or all")
    if not 0 <= float(data.get("start_delay_s", 10)) <= 600:
        raise ValueError("start_delay_s must be 0-600")


def total_seconds(data):
    return (float(data.get("start_delay_s", 10)) + float(data.get("still_s", 5))
            + sum(float(step["seconds"]) for step in data["steps"]))


def motor_percents(stab, setpoints):
    """Thruster-order percents in the positive-force convention to signed motor percents."""
    out = []
    for value, thrust_map in zip(setpoints, stab.maps):
        if not value:
            out.append(0.0)
            continue
        limit = thrust_map.max_percent
        magnitude = min(abs(value), limit)
        out.append(magnitude * (1 if value > 0 else -1) * thrust_map.forward_sign * thrust_map.polarity)
    return stab._limit_active(out)


def setpoints_from(table):
    values = [0.0] * 6
    for key, value in (table or {}).items():
        values[THRUSTER_KEYS[key]] = float(value)
    return values


def commanded_percents(stab, item):
    """Signed motor percents for a manual step or kick: its "pct", or its "N" through the thrust maps."""
    if "N" in item:
        forces = setpoints_from(item["N"])
        return stab._limit_active([thrust_map.to_percent(force) for force, thrust_map in zip(forces, stab.maps)])
    return motor_percents(stab, setpoints_from(item.get("pct")))


class Sequence:
    """Mission for controlsd: arms itself, then runs the steps of a sequence file."""

    exit_on_done = True

    def __init__(self, stabilizer, data, imu_timeout_s=0.05):
        self.stab = stabilizer
        self.data = data
        self.steps = data["steps"]
        self.base_params = copy.deepcopy(stabilizer.params)
        self.start_delay_s = float(data.get("start_delay_s", 10))
        self.still_s = float(data.get("still_s", 5))
        self.kick_lead_s = float(data.get("kick_lead_s", stabilizer.params["motor"]["reversal_s"] + 0.1))
        self.imu_timeout_s = imu_timeout_s
        self.mode = DISARMED
        self.mode_since = 0.0
        self.reason = ""
        self.step_index = None
        self.step_since = 0.0
        self.settle_since = None
        self.gyro_samples, self.accel_samples = [], []
        self.last_info = None
        self.controlling = False

    # Interface used by controlsd -------------------------------------------------

    def _enter(self, mode, now, reason=""):
        self.mode, self.mode_since, self.reason = mode, now, reason

    def arm(self, now):
        if self.mode == DISARMED:
            self._enter(START_DELAY, now, f"{self.data.get('name', 'sequence')}: {len(self.steps)} steps after "
                                          f"{self.start_delay_s:g} s; put the vehicle in the water")

    def abort(self, now, reason):
        if self.mode != ABORT:
            self.controlling = False
            self._enter(ABORT, now, reason)

    def record_imu(self, gyro_rad_s, accel_g):
        if self.mode == SURFACE_CAL:
            self.gyro_samples.append(np.asarray(gyro_rad_s, dtype=float))
            self.accel_samples.append(np.asarray(accel_g, dtype=float))

    def step(self, now, health):
        if self.mode not in (DISARMED, DONE, ABORT):
            if health.imu_age_s > self.imu_timeout_s:
                self.abort(now, f"IMU sample {health.imu_age_s * 1000:.0f} ms old")
            elif not health.link_ok:
                self.abort(now, "ESP32 link failed")
        if self.mode == START_DELAY and now - self.mode_since >= self.start_delay_s:
            self.gyro_samples, self.accel_samples = [], []
            self.settle_since = now
            self._enter(SURFACE_CAL, now, "settling: thrusters off, measuring gyro bias")
        elif self.mode == SURFACE_CAL and now - self.mode_since >= self.still_s:
            self._finish_settling(now)
        if self.step_index is not None and self.mode not in (DONE, ABORT):
            if now - self.step_since >= float(self.steps[self.step_index]["seconds"]):
                self._start_step(self.step_index + 1, now)
        if self.step_index is None or self.mode in (DONE, ABORT):
            self.controlling = False
            return self.stab.idle(now)
        return self._run_step(now)

    # Steps ---------------------------------------------------------------------

    def _finish_settling(self, now):
        moving = (len(self.gyro_samples) > 10
                  and np.max(np.std(self.gyro_samples, axis=0)) > STILL_GYRO_STD)
        if moving and now - self.settle_since < MAX_SETTLE_S:
            self.gyro_samples, self.accel_samples = [], []
            self._enter(SURFACE_CAL, now, "moving: waiting for it to settle")
            return
        if len(self.gyro_samples) > 10:
            self.stab.attitude.bias = np.mean(self.gyro_samples, axis=0)
            self.stab.attitude.initialize(np.mean(self.accel_samples, axis=0), self.stab.attitude.yaw)
        note = f" (still moving after {MAX_SETTLE_S:g} s; bias taken anyway)" if moving else ""
        self.reason = "settled" + note
        self._start_step(0, now)

    def _start_step(self, index, now):
        if index >= len(self.steps):
            self.step_index = None
            self.controlling = False
            self._enter(DONE, now, "sequence complete")
            return
        self.step_index, self.step_since = index, now
        step = self.steps[index]
        kind = step["type"]
        stab = self.stab
        stab.reset_control()
        if kind in ("tilt", "heave"):
            params = copy.deepcopy(self.base_params)
            bandwidth = float(step.get("bandwidth", 2.5))
            params["control"]["attitude_bandwidth_rad_s"] = bandwidth
            if "tilt_clip_deg" in step:
                params["control"]["max_tilt_rate_rad_s"] = math.radians(float(step["tilt_clip_deg"])) * bandwidth
            stab.params = params
            stab.gains = derive_gains(params)
            stab.use_integral = bool(step.get("integral", True))
            limit = float(step.get("integral_Nm", 0.15))
            stab.integral_limit_Nm = np.array([limit, limit, min(limit, 0.05)])
            stab.cancel_buoyancy_force = False
            stab.buoyancy_feedforward = False
            every = step.get("thrusters", "vertical") == "all"
            stab.healthy[:] = every
            stab.healthy[list(VERTICAL_THRUSTERS)] = True
            stab.control_yaw = every
            stab.target = Target(yaw=stab.attitude.yaw, hold_yaw=every)
        label = step.get("label") or self._describe(step)
        self._enter(kind.upper(), now, f"step {index + 1}/{len(self.steps)}: {label}")

    @staticmethod
    def _describe(step):
        kind = step["type"]
        if kind == "tilt":
            text = f"tilt hold, bandwidth {step.get('bandwidth', 2.5)}"
            if "tilt_clip_deg" in step:
                text += f", clip {step['tilt_clip_deg']} deg"
            return text + f", {len(step.get('kicks', []))} kicks, {step['seconds']} s"
        if kind == "manual":
            what = f"{step['N']} N" if "N" in step else f"{step.get('pct', {})} %"
            return f"manual {what} for {step['seconds']} s"
        if kind == "heave":
            lift = float(step.get("lift_N", 0))
            return f"level and push {'up' if lift >= 0 else 'down'} {abs(lift):g} N for {step['seconds']} s"
        return f"still {step['seconds']} s"

    def _active_kick(self, step, elapsed):
        """(kick, True while in its all-zero lead) or (None, False)."""
        for kick in step.get("kicks", []):
            start = float(kick["at"])
            if start <= elapsed < start + self.kick_lead_s + float(kick.get("seconds", 0.5)):
                return kick, elapsed < start + self.kick_lead_s
        return None, False

    def _run_step(self, now):
        step = self.steps[self.step_index]
        kind = step["type"]
        stab = self.stab
        if kind == "still":
            self.controlling = False
            return stab.idle(now)
        if kind == "manual":
            self.controlling = False
            stab.idle(now)
            return commanded_percents(stab, step)
        kick, in_lead = self._active_kick(step, now - self.step_since)
        if kick is not None:
            # Keep the estimators running, but do not let the integral wind
            # up against the push the kick makes on purpose.
            self.controlling = False
            stab.idle(now)
            return [0.0] * 6 if in_lead else commanded_percents(stab, kick)
        self.controlling = True
        extra = None
        if kind == "heave":
            # Body Z points down: a positive lift is a negative Z force.
            extra = np.array([0, 0, -float(step.get("lift_N", 0)), 0, 0, 0])
        percents, self.last_info = stab.step(now, extra_wrench=extra)
        return percents
