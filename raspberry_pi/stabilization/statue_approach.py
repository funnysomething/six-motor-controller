"""Find the Testudo statue with the AI camera, steer to it and touch it: controlsd --mode statue.

The camera runner sends each frame's statue tracks (runtime/vision_link.py). This mission turns them into a
heading and a depth correction. It never uses the sonars. Phases:

    WAIT_VISION  thrusters off until the first camera frame: the network takes ~45 s to load after boot.
                 Keep the vehicle out of the water; the video starts here.
    START_DELAY  camera recording: time to put the vehicle in the water, thrusters off
    SURFACE_CAL  still: level, thrusters off. Navigation starts after it; run_s counts from here.
                 The gyro bias comes from the bench, while controlsd waits for the camera (BenchGyro): in the
                 water the vehicle drifts 1-2 deg/s, and a bias taken then reads that drift as a turn of the
                 other sign, so the rate loop holds the vehicle still while it thinks it is scanning.
    SCAN         hold level and look straight ahead first: the vehicle usually starts facing the statue.
                 Then sweep slowly left and right around that heading, wider each time: +-45, +-120 and
                 +-180 deg at 5 deg/s, stopping the turn at each end before turning back. After a whole set with
                 nothing seen, SINK (at most twice), then sweep again, until the time limit.
                 Every 6 s of sweeping it lifts gently for 2 s on T3-T5 alone, so a vehicle that sinks
                 slowly stays up.
    SINK         level, push down gently for a few seconds on T3-T5, then SCAN again
    APPROACH     turn toward the statue at up to 4 deg/s; push forward gently on T1 and T2 only when it is
                 near the image centre and the vehicle is not turning. When it sits well above or below the
                 centre, stop and heave on T3-T5 until it is centred.
    LOST         statue not seen for a moment: hold the heading, then SCAN around that heading, first toward
                 the side it was last seen
    TOUCH        it fills the frame and is centred vertically: a timed forward push
    BACK_OFF     coast with the thrusters off, then a gentle reverse push, then DONE

Turning is a rate loop on the gyro, not a heading target: the vehicle is light in yaw and coasts for seconds
after a push, so chasing a heading spun it at 30-77 deg/s in the 2026-12-08 tank run. A turn the other way
always waits until the current turn has stopped, or for at most 4 s.

The run never ends early for a mission reason: not finding the statue, losing the camera for a while,
spinning, tilting or a slow control loop only pause or slow it, and it carries on until the time limit or
until it has touched the statue and backed off. A stale IMU or a lost ESP32 link pauses the thrusters until
they come back. The one exception is the enclosure pressure check: a rise of 20 hPa, a likely leak, stops
the thrusters for good.

Turning and pushing forward use T1 and T2 with T3-T5 only for level; heave uses T3-T5 alone. The two never
run together, so the run fits the 3-thrusters-at-once limit.

Which statue: a track marked real (the reflection pair rule decided it) if there is one, otherwise the
largest track not marked as a reflection. A lone statue with no reflection in view stays undecided in the
vision state, so waiting for "confirmed" would never start. With any_statue (--any-statue) the labels are
ignored: it steers to the first statue track it sees, reflection or not, and keeps that track while it is
in view; when that track is gone, it takes the largest.

Bearing: the camera is taken to look straight ahead along body X, level, with image right to starboard.
The heading goal is the yaw at the frame's time plus the bearing, so the camera's delay does not make
the vehicle overshoot.
"""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, replace
import math
import time

import numpy as np

from .control import Target
from .mathutil import wrap_pi
from .sequence import MAX_SETTLE_S, STILL_GYRO_STD
from .supervisor import ABORT, DISARMED, DONE, START_DELAY, SURFACE_CAL, VERTICAL_THRUSTERS

WAIT_VISION, SCAN, SINK, APPROACH, LOST, TOUCH, BACK_OFF = (
    "WAIT_VISION", "SCAN", "SINK", "APPROACH", "LOST", "TOUCH", "BACK_OFF")
ACTIVE = (SCAN, SINK, APPROACH, LOST, TOUCH, BACK_OFF)


@dataclass
class ApproachPlan:
    start_delay_s: float = 10.0
    still_s: float = 5.0
    run_s: float = 200.0  # navigation time: from the end of the still period to giving up
    vision_gap_s: float = 2.0  # no message this long: hold still until the camera is back
    any_statue: bool = False  # ignore the reflection labels; follow the first statue track seen
    focal_px: float = 1283.0  # at 1280 wide: the 965 px lens value times 1.33 for water behind a flat port
    # Turning. Yaw is light and barely damped: on 2026-12-07 a 0.1 N push on T1 and T2 for 2 s reached
    # 32-44 deg/s and the vehicle coasted at 11-14 deg/s after it. So the mission sets the turn rate from the
    # gyro, with torque capped below full power, and stops the turn before it reverses.
    max_rate_dps: float = 12.0
    yaw_kp_Nm_per_rad_s: float = 0.25
    yaw_ki_Nm_per_rad: float = 0.05
    yaw_integral_Nm: float = 0.008
    max_yaw_torque_Nm: float = 0.035  # > 2*min_push_N*yaw_arm_m so turns run continuously, not pulsed
    brake_torque_Nm: float = 0.04  # when it turns too fast or the wrong way
    overshoot_coast_dps: float = 3.5  # coast down on drag instead of reversing thrusters on mild overshoot
    heading_gain: float = 0.8  # deg/s of turn per degree of heading error
    heading_deadband_deg: float = 1.5
    # The tank drifts the vehicle 1-2 deg/s with the thrusters off, and the gyro is noisy with them on, so
    # "stopped" is a smoothed rate under stopped_dps, and no wait for it lasts longer than stop_max_s.
    rate_smoothing_s: float = 0.25
    stopped_dps: float = 2.0
    stopped_hold_s: float = 0.3
    stop_max_s: float = 2.0
    # Thrust under 0.02 N per thruster is sent as zero, so a small correction never reached T1 and T2.
    # A rate error past min_torque_error_dps gets at least this much torque.
    min_yaw_torque_Nm: float = 0.008
    min_torque_error_dps: float = 0.75
    # Scan: look ahead, then sweep left and right at about one degree per camera frame.
    look_ahead_s: float = 4.0
    scan_rate_dps: float = 5.0
    sweep_deg: tuple = (45.0, 120.0, 180.0)  # with 53 deg of view: +-71, +-146 deg, then all round
    max_sinks: int = 2
    sink_N: float = 0.35
    sink_s: float = 3.0
    confirm_frames: int = 3  # of the last 5 messages, before a scan turns toward a sighting
    lost_s: float = 1.5
    lost_hold_s: float = 2.0
    surge_N: float = 0.45  # T1 and T2 together (> 2*min_push_N so forward push runs continuously)
    align_deg: float = 16.0  # no forward push past this heading error, full push inside half of it
    surge_max_rate_dps: float = 8.0  # nor while turning faster than this
    heave_start_deg: float = 10.0  # statue this far above or below the centre: stop and heave
    heave_stop_deg: float = 4.0
    heave_N: float = 0.40  # downward heave (> 3*min_push_N for continuous T3-T5 thrust)
    heave_up_N: float = 0.55  # stronger upward heave to overcome sinking and reverse_ratio=0.8
    # Heave runs T3-T5 alone, so T1 and T2 cannot hold the heading meanwhile: in bursts, with the
    # heading put right between them.
    heave_max_s: float = 2.5
    heave_rest_s: float = 0.8
    touch_fill: float = 0.8  # statue box height over frame height: about 0.3 m from a 25 cm statue
    touch_N: float = 0.40
    touch_s: float = 6.0  # no sensor feels the contact: push this long
    coast_s: float = 2.0  # thrusters off between the forward touch and the reverse push
    back_N: float = 0.40
    back_s: float = 3.5
    # Small pushes as pulses (Pulser). Each pulse is min_push_N on each thruster that makes it.
    min_push_N: float = 0.1
    pulse_s: float = 0.10  # shorter pulse for smoother trim without overshooting target rate
    yaw_arm_m: float = 0.103  # T1 and T2 either side of the centre: torque = 2 * push * arm
    # On 2026-12-08 at 16:06 a push to starboard turned the vehicle to port, the reverse of the 12-07
    # dof_check with the same PWM, so braking a slow turn spun it up to 44 deg/s. yaw_sign multiplies every
    # turning push. The mission also checks it: if over sign_window_s the turning push it sent adds up to
    # more than sign_impulse_Nms and the turn rate moved more than sign_dps the other way, it flips the sign.
    yaw_sign: float = 1.0
    check_yaw_sign: bool = True
    sign_window_s: float = 1.5
    sign_impulse_Nms: float = 0.025
    sign_dps: float = 10.0
    buoyancy_N: float = 0.0  # net buoyancy, positive floats: a steady push down of this much
    # The vehicle sank slowly while sweeping on 2026-12-08. Lifting needs T3-T5 together, and turning needs
    # T1 and T2, more than the 3 thrusters allowed at once, so the sweep lifts in bursts: every
    # lift_every_s of sweeping, scan_lift_N up on T3-T5 alone for lift_s while the turn coasts.
    scan_lift_N: float = 0.45
    lift_every_s: float = 4.5
    lift_s: float = 1.8
    imu_timeout_s: float = 0.05
    max_pressure_rise_hPa: float = 20.0


@dataclass
class Sighting:
    t: float  # time.monotonic() of the frame
    track_id: int
    label: str
    bearing: float  # rad, positive to starboard
    elevation: float  # rad, positive below the image centre
    fill: float  # box height over frame height
    clipped: tuple


def pick_statue(message, focal_px, any_statue=False, keep_id=None):
    """The statue to steer to in one camera message, or None.

    any_statue ignores the reflection labels: every statue track counts, and the track keep_id, the one
    it has been following, is kept while it is in view; otherwise the largest.
    """
    area = lambda t: max(0.0, t["box"][2] - t["box"][0]) * max(0.0, t["box"][3] - t["box"][1])
    if any_statue:
        tracks = list(message.get("tracks", ()))
        if not tracks:
            return None
        kept = [t for t in tracks if keep_id is not None and t.get("id") == keep_id]
        track = kept[0] if kept else max(tracks, key=area)
    else:
        tracks = [t for t in message.get("tracks", ()) if t.get("label") != "reflection"]
        if not tracks:
            return None
        real = [t for t in tracks if t.get("label") == "real"]
        track = max(real or tracks, key=area)
    width, height = message.get("frame", (1280, 960))
    focal = focal_px * width / 1280.0
    x0, y0, x1, y1 = track["box"]
    return Sighting(t=float(message["t"]), track_id=track.get("id", 0), label=track.get("label", ""),
                    bearing=math.atan2((x0 + x1) / 2 - width / 2, focal),
                    elevation=math.atan2((y0 + y1) / 2 - height / 2, focal),
                    fill=(y1 - y0) / height, clipped=tuple(track.get("clipped", ())))


class Pulser:
    """Sends a push too small to spin the propellers as short pulses that do spin them.

    A push at or above `amplitude` passes through. A smaller one is summed over time, and each time the
    sum reaches amplitude * pulse_s a pulse of `amplitude` runs for pulse_s, so the average push is the
    one asked for.
    """

    def __init__(self, amplitude, pulse_s):
        self.amplitude, self.pulse_s = amplitude, pulse_s
        self.reset()

    def reset(self):
        self.sum, self.until, self.sign, self.last = 0.0, -math.inf, 0.0, None

    def __call__(self, now, value):
        dt = 0.02 if self.last is None else max(0.0, min(0.1, now - self.last))
        self.last = now
        if self.amplitude <= 0 or abs(value) >= self.amplitude:
            self.sum, self.until = 0.0, -math.inf
            return value
        self.sum += value * dt
        if now < self.until:
            return self.sign * self.amplitude
        quantum = self.amplitude * self.pulse_s
        if abs(self.sum) >= quantum:
            self.sign = math.copysign(1.0, self.sum)
            self.sum -= self.sign * quantum
            self.until = now + self.pulse_s
            return self.sign * self.amplitude
        return 0.0


BENCH_STILL_STD = 0.02  # rad/s, about 1 deg/s: on a bench with the fan on; handling it is far more
BENCH_WINDOW = 300  # samples, about 3 s at 100 Hz


class BenchGyro:
    """Reads the gyro while controlsd waits for the camera, so the bias comes from a still bench.

    Use sample_for as the sleep of VisionRecorder.wait_ready. bias() is the mean of the latest 3 s in which
    the vehicle sat still, in body axes, or None if it never did.
    """

    def __init__(self, read_motion, correct_gyro, clock, sleep=time.sleep):
        self.read_motion, self.correct_gyro, self.clock, self.sleep = read_motion, correct_gyro, clock, sleep
        self.window = deque(maxlen=BENCH_WINDOW)
        self.still_mean = None
        self.errors = 0

    def sample_for(self, seconds):
        end = self.clock() + seconds
        while True:
            try:
                gyro, _ = self.read_motion()
                self.window.append(np.asarray(self.correct_gyro(gyro), dtype=float))
            except OSError:
                self.errors += 1
            if len(self.window) == BENCH_WINDOW and np.max(np.std(self.window, axis=0)) < BENCH_STILL_STD:
                self.still_mean = np.mean(self.window, axis=0)
            left = end - self.clock()
            if left <= 0:
                return
            self.sleep(min(0.01, left))

    def bias(self):
        return None if self.still_mean is None else self.still_mean.copy()


class StatueApproach:
    """Mission for controlsd. `vision` has poll(), returning the camera messages that arrived."""

    exit_on_done = True
    active_phases = ACTIVE
    approach_phases = (APPROACH,)
    committed_phases = (TOUCH, BACK_OFF)  # run to the end: no camera pause, no time limit
    sign_check_phases = (SCAN, APPROACH, LOST)  # turning alone here, so the yaw sign can be judged
    timeout_result = "statue not touched"

    def __init__(self, stabilizer, vision, plan=None):
        self.stab = stabilizer
        self.vision = vision
        self.plan = plan or ApproachPlan()
        self.mode, self.mode_since, self.reason = DISARMED, 0.0, ""
        self.gyro_samples, self.accel_samples = [], []
        self.settle_since = None
        self.last_info = None
        self.controlling = False
        self.headings = deque()  # (time, yaw) at every control step, for the frame-time lookup
        self.first_message_at = self.last_message_at = None
        self.navigation_started_at = None
        self.countdown_s = None  # whole seconds until navigation, printed once each
        self.messages = 0
        self.seen = deque(maxlen=5)  # True per message with a statue in it
        self.sighting = None  # latest
        self.goal_yaw = None
        self.heaving_since = None
        self.scan_stage = None  # "look", "sweep" or "stop"
        self.scan_stage_since = 0.0
        self.scan_centre = self.scan_last_yaw = None
        self.scan_first_side = 1.0
        self.look_s = 0.0
        self.scan_offset = 0.0  # turned since the sweep centre, unwrapped
        self.leg = 0  # sweep leg: 0 to one side at the first width, 1 back to the other side, ...
        self.sinks = 0
        self.lift_until = 0.0
        self.lift_next = None
        self.heave_rest_until = 0.0
        self.paused = None  # why the thrusters are paused, or None
        self.rate_ref = self.rate = self.raw_rate = self.yaw_torque = 0.0
        self.last_rate_at = None
        self.braking_since = None
        self.yaw_integral = 0.0
        self.braking = False
        self.stopped_since = None
        self.last_control = None
        self.sweeps_done = 0
        self.surge = self.heave = 0.0
        self.touched = False
        p = self.plan
        # The sweep uses gentler yaw gains and waits longer for each turn to stop.
        self.scan_yaw = replace(
            p, max_rate_dps=5.0, yaw_kp_Nm_per_rad_s=0.15, yaw_integral_Nm=0.006,
            max_yaw_torque_Nm=0.012, brake_torque_Nm=0.02, overshoot_coast_dps=0.0,
            stopped_dps=1.5, stopped_hold_s=0.5, stop_max_s=4.0, min_yaw_torque_Nm=0.005,
            pulse_s=0.15, sign_impulse_Nms=0.015, sign_dps=6.0,
        )
        yaw_pulse_Nm = 2 * p.min_push_N * p.yaw_arm_m
        self.yaw_pulse = Pulser(yaw_pulse_Nm, p.pulse_s)
        self.scan_yaw_pulse = Pulser(yaw_pulse_Nm, self.scan_yaw.pulse_s)
        self.surge_pulse = Pulser(2 * p.min_push_N, p.pulse_s)  # T1 and T2
        self.heave_pulse = Pulser(3 * p.min_push_N, p.pulse_s)  # T3-T5
        self.yaw_sent = self.surge_sent = self.heave_sent = 0.0
        self.yaw_sign = p.yaw_sign
        self.sign_history = deque()  # (time, push sent before the sign, rate)
        self.sign_flips = 0
        self.bench_bias = None  # set by controlsd from BenchGyro, body axes
        self.bias_source = None

    # Interface used by controlsd ---------------------------------------------------------

    def _enter(self, mode, now, reason=""):
        self.mode, self.mode_since = mode, now
        if reason:
            self.reason = reason

    def arm(self, now):
        if self.mode == DISARMED:
            self._enter(WAIT_VISION, now, "waiting for the camera to start recording; "
                                          "keep the vehicle out of the water")

    def abort(self, now, reason):
        if self.mode != ABORT:
            self.controlling = False
            self._enter(ABORT, now, reason)

    def record_imu(self, gyro_rad_s, accel_g):
        if self.mode == SURFACE_CAL:
            self.gyro_samples.append(np.asarray(gyro_rad_s, dtype=float))
            self.accel_samples.append(np.asarray(accel_g, dtype=float))

    def phase_text(self):
        """One line for the camera video: the phase and what it is doing in it."""
        text = self.mode
        if self.mode == SCAN and self.scan_stage:
            if self.scan_stage == "sweep":
                side, width = self._leg_goal()
                text += f" sweep {'right' if side > 0 else 'left'} to {math.degrees(width):.0f} deg"
            else:
                text += f" {self.scan_stage}"
        elif self.mode == APPROACH:
            text += " heave" if self.heaving_since is not None else (" forward" if self.surge else " turn")
        elif self.mode == START_DELAY:
            text += " put it in the water"
        if self.paused:
            text += f" | paused: {self.paused}"
        if self.sign_flips:
            text += " | yaw sign flipped"
        return text

    def log_fields(self):
        s = self.sighting
        deg = lambda v: None if v is None else round(math.degrees(v), 2)
        age = None
        if self.last_message_at is not None and self.stab.last_step is not None:
            age = round(self.stab.last_step - self.last_message_at, 3)
        return dict(
            statue_phase=self.mode, vision_messages=self.messages, vision_age_s=age,
            camera_recording=self.first_message_at is not None, countdown_s=self.countdown_s,
            statue_seen=None if s is None else dict(t=s.t, id=s.track_id, label=s.label, bearing_deg=deg(s.bearing),
                                                    elevation_deg=deg(s.elevation), fill=round(s.fill, 3),
                                                    clipped=list(s.clipped)),
            goal_yaw_deg=deg(self.goal_yaw), scan_offset_deg=round(math.degrees(self.scan_offset), 1),
            sweep_leg=self.leg, sweeps_done=self.sweeps_done, scan_stage=self.scan_stage, paused=self.paused,
            surge_N=round(self.surge, 3),
            heave_N=round(self.heave, 3), heaving=self.heaving_since is not None,
            yaw_rate_dps=round(math.degrees(self.rate), 2), yaw_rate_raw_dps=round(math.degrees(self.raw_rate), 2), yaw_rate_ref_dps=round(math.degrees(self.rate_ref), 2),
            yaw_torque_Nm=round(self.yaw_torque, 4), yaw_sent_Nm=round(self.yaw_sent, 4),
            surge_sent_N=round(self.surge_sent, 3), yaw_sign=self.yaw_sign, yaw_sign_flips=self.sign_flips, heave_sent_N=round(self.heave_sent, 3), braking=self.braking, gyro_bias_source=self.bias_source)

    def step(self, now, health):
        plan = self.plan
        if self.mode not in (DISARMED, DONE, ABORT):
            if health.enclosure_pressure_rise_hPa > plan.max_pressure_rise_hPa:
                self.abort(now, "enclosure pressure rose: possible leak")
        self._read_vision(now)
        elapsed = now - self.mode_since
        if self.mode == WAIT_VISION:
            if self.first_message_at is not None:
                self._enter(START_DELAY, now, f"camera recording: put the vehicle in the water now; "
                                              f"navigation starts in {plan.start_delay_s + plan.still_s:g} s")
        elif self.mode == START_DELAY and elapsed >= plan.start_delay_s:
            self.gyro_samples, self.accel_samples = [], []
            self.settle_since = now
            self._enter(SURFACE_CAL, now, "settling: thrusters off, measuring gyro bias")
        elif self.mode == SURFACE_CAL and elapsed >= plan.still_s:
            self._finish_settling(now)
        if (self.mode in self.active_phases and now - self.navigation_started_at > plan.run_s
                and self.mode not in self.committed_phases):
            self._enter(DONE, now, f"time limit {plan.run_s:g} s: {self.timeout_result}")
        self._countdown(now)
        self._remember_heading(now)
        if self.mode not in self.active_phases:
            self.controlling = False
            self.surge = self.heave = 0.0
            return self.stab.idle(now)
        # Pause, never end: thrusters off while the IMU or the ESP32 link is out, then carry on.
        pause = None
        if health.imu_age_s > plan.imu_timeout_s:
            pause = "IMU not reading"
        elif not health.link_ok:
            pause = "ESP32 link not answering"
        if pause:
            if self.paused != pause:
                print(f"paused: {pause}: thrusters off until it is back", flush=True)
                self.paused = pause
            return self._idle(now)
        if self.paused in ("IMU not reading", "ESP32 link not answering"):
            print("resumed", flush=True)
            self.paused = None
        return self._control(now)

    def _countdown(self, now):
        """From the camera's first frame to navigation: print the seconds left, once each."""
        if self.mode == START_DELAY:
            left = self.plan.start_delay_s - (now - self.mode_since) + self.plan.still_s
        elif self.mode == SURFACE_CAL:
            left = self.plan.still_s - (now - self.mode_since)
        else:
            self.countdown_s = None
            return
        seconds = max(0, math.ceil(left))
        if seconds != self.countdown_s:
            self.countdown_s = seconds
            what = "put it in the water" if self.mode == START_DELAY else "in the water, keep it still"
            print(f"camera recording | {what} | navigation starts in {seconds} s", flush=True)

    # Settling and checks ----------------------------------------------------------------

    def _finish_settling(self, now):
        moving = len(self.gyro_samples) > 10 and np.max(np.std(self.gyro_samples, axis=0)) > STILL_GYRO_STD
        if moving and now - self.settle_since < MAX_SETTLE_S:
            self.gyro_samples, self.accel_samples = [], []
            self._enter(SURFACE_CAL, now, "moving: waiting for it to settle")
            return
        if len(self.gyro_samples) > 10:
            water = np.mean(self.gyro_samples, axis=0)
            if self.bench_bias is not None:
                self.stab.attitude.bias = np.asarray(self.bench_bias, dtype=float)
                self.bias_source = "bench"
                drift = math.degrees(water[2] - self.bench_bias[2])
                print(f"gyro bias from the bench; in the water it turned {drift:+.1f} deg/s while settling",
                      flush=True)
            else:
                self.stab.attitude.bias = water
                self.bias_source = "water"
                print("gyro bias from the water: no still bench reading, so a drift while settling "
                      "reads as a turn", flush=True)
            self.stab.attitude.initialize(np.mean(self.accel_samples, axis=0), self.stab.attitude.yaw)
        stab = self.stab
        stab.reset_control()
        stab.cancel_buoyancy_force = False
        stab.buoyancy_feedforward = bool(stab.params["hydro"].get("verified"))
        self.headings.clear()
        self.navigation_started_at = now
        self._start_scan(now, self.stab.attitude.yaw, 1.0, self.plan.look_ahead_s,
                         f"settled; looking ahead, then sweeping; navigating for up to {self.plan.run_s:g} s" +
                         (f" (still moving after {MAX_SETTLE_S:g} s; bias taken anyway)" if moving else ""))

    # Vision ------------------------------------------------------------------------------

    def _read_vision(self, now):
        for message in self.vision.poll():
            if self.first_message_at is None:
                self.first_message_at = now
            self.last_message_at = now
            self.messages += 1
            self._on_frame(now, message)

    def _on_frame(self, now, message):
        keep = None if self.sighting is None else self.sighting.track_id
        sighting = pick_statue(message, self.plan.focal_px, self.plan.any_statue, keep)
        self.seen.append(sighting is not None)
        if sighting is not None:
            self.sighting = sighting
            self._on_sighting(now, sighting)

    def _remember_heading(self, now):
        self.headings.append((now, self.stab.attitude.yaw))
        while self.headings and now - self.headings[0][0] > 3.0:
            self.headings.popleft()

    def _yaw_at(self, t):
        if not self.headings:
            return self.stab.attitude.yaw
        times = [h[0] for h in self.headings]
        i = min(bisect_left(times, t), len(times) - 1)
        if i > 0 and abs(times[i - 1] - t) < abs(times[i] - t):
            i -= 1
        return self.headings[i][1]

    def _on_sighting(self, now, sighting):
        plan = self.plan
        self.goal_yaw = wrap_pi(self._yaw_at(sighting.t) + sighting.bearing)
        if self.mode in (SCAN, SINK, LOST) and sum(self.seen) >= min(plan.confirm_frames, self.seen.maxlen):
            if self.mode == SINK:
                return  # finish the push first; the scan after it turns toward the statue at once
            self._enter(APPROACH, now, f"statue seen at {math.degrees(sighting.bearing):+.0f} deg: approaching")

    # Control -----------------------------------------------------------------------------

    def _start_scan(self, now, centre_yaw, first_side, look_s, reason):
        """Sweep around centre_yaw, first toward first_side (+1 starboard, -1 port), after looking for look_s."""
        self.scan_centre = centre_yaw
        self.scan_offset = wrap_pi(self.stab.attitude.yaw - centre_yaw)
        self.scan_last_yaw = self.stab.attitude.yaw
        self.scan_first_side = first_side
        self.leg = 0
        self.look_s = look_s
        self.heaving_since = None
        self.scan_yaw_pulse.reset()
        self.scan_stage, self.scan_stage_since = "look", now
        self._enter(SCAN, now, reason)

    def _lift_due(self, now):
        """True during a lift burst of the sweep."""
        plan = self.plan
        if plan.scan_lift_N <= 0:
            return False
        if now < self.lift_until:
            return True
        if self.lift_next is None or self.lift_next < now - plan.lift_every_s:  # first sweep, or after a pause
            self.lift_next = now + plan.lift_every_s
        if now >= self.lift_next:
            self.lift_until = now + plan.lift_s
            self.lift_next = self.lift_until + plan.lift_every_s
            return True
        return False

    def _sweep_widths(self):
        return self.plan.sweep_deg

    def _leg_goal(self):
        """(side, width) of the current sweep leg: +-30, +-60, ... deg, first to scan_first_side."""
        widths = self._sweep_widths()
        width = widths[min(self.leg // 2, len(widths) - 1)]
        side = self.scan_first_side * (1.0 if self.leg % 2 == 0 else -1.0)
        return side, math.radians(width)

    # Turn rate ---------------------------------------------------------------------------

    @property
    def _yaw_plan(self):
        return self.scan_yaw if self.mode == SCAN else self.plan

    def _measure_rate(self, now):
        stab = self.stab
        self.raw_rate = float(stab.gyro[2] - stab.attitude.bias[2])  # body Z: positive turns to starboard
        dt = 0.02 if self.last_rate_at is None else max(0.0, min(0.1, now - self.last_rate_at))
        self.last_rate_at = now
        a = min(1.0, dt / max(self.plan.rate_smoothing_s, 1e-6))
        self.rate += a * (self.raw_rate - self.rate)

    def _stopped(self, now):
        """True once the turn rate has stayed under stopped_dps for stopped_hold_s."""
        plan = self._yaw_plan
        if abs(self.rate) >= math.radians(plan.stopped_dps):
            self.stopped_since = None
            return False
        if self.stopped_since is None:
            self.stopped_since = now
        return now - self.stopped_since >= plan.stopped_hold_s

    def _yaw_torque(self, now, rate_ref):
        """Torque about body Z for this turn rate. A turn the other way is stopped first: the vehicle
        coasts for seconds after a push, so reversing at once would overshoot."""
        plan = self._yaw_plan
        dt = 0.02 if self.last_control is None else max(0.0, min(0.1, now - self.last_control))
        self.last_control = now
        limit = math.radians(plan.max_rate_dps)
        rate_ref = max(-limit, min(limit, rate_ref))
        moving_other_way = rate_ref * self.rate < 0 and abs(self.rate) >= math.radians(plan.stopped_dps)
        if moving_other_way and not self.braking:
            self.braking, self.braking_since = True, now
        if self.braking:
            rate_ref = 0.0
            # Stopped, or as slow as it will get: the drift may never let it reach stopped_dps.
            if self._stopped(now) or now - self.braking_since >= plan.stop_max_s:
                self.braking = False
        self.rate_ref = rate_ref
        error = rate_ref - self.rate
        # Coast down on water drag when turning the right way and only mildly above rate_ref,
        # instead of firing opposite-direction pulses that trigger reversal pauses and oscillation.
        mild_overshoot = (rate_ref * self.rate > 0 and abs(self.rate) > abs(rate_ref)
                          and abs(self.rate) <= abs(rate_ref) + math.radians(plan.overshoot_coast_dps))
        if mild_overshoot and not self.braking:
            self.yaw_torque = 0.0
            return 0.0
        if self.braking or abs(self.rate) > limit * 1.5:
            self.yaw_integral = 0.0
            cap = plan.brake_torque_Nm
        else:
            self.yaw_integral += error * dt
            self.yaw_integral = max(-plan.yaw_integral_Nm / plan.yaw_ki_Nm_per_rad,
                                    min(plan.yaw_integral_Nm / plan.yaw_ki_Nm_per_rad, self.yaw_integral))
            cap = plan.max_yaw_torque_Nm
        torque = plan.yaw_kp_Nm_per_rad_s * error + plan.yaw_ki_Nm_per_rad * self.yaw_integral
        if abs(error) > math.radians(plan.min_torque_error_dps) and torque * error > 0:
            torque = math.copysign(max(abs(torque), plan.min_yaw_torque_Nm), torque)
        self.yaw_torque = max(-cap, min(cap, torque))
        return self.yaw_torque

    def _heading_rate(self, goal_yaw):
        """Turn rate toward goal_yaw: proportional, capped, zero within the deadband."""
        if goal_yaw is None:
            return 0.0
        error = wrap_pi(goal_yaw - self.stab.attitude.yaw)
        if abs(error) < math.radians(self.plan.heading_deadband_deg):
            return 0.0
        return self.plan.heading_gain * error

    # Thruster sets -----------------------------------------------------------------------

    def _horizontal(self, now, rate_ref, surge):
        """Level on T3-T5; turn rate and forward push on T1 and T2."""
        stab = self.stab
        stab.healthy[:] = True
        stab.control_yaw = False  # the mission's own rate loop turns the vehicle
        stab.target = Target(yaw=stab.attitude.yaw, hold_yaw=False)
        torque = self._yaw_torque(now, rate_ref)
        self.surge, self.heave = surge, 0.0
        self.surge_sent = self.surge_pulse(now, surge)
        yaw_pulse = self.scan_yaw_pulse if self.mode == SCAN else self.yaw_pulse
        # When surge already keeps both T1 and T2 spinning above min_push_N, pass differential yaw
        # torque straight through instead of chopping it into pulses.
        min_N = self.plan.min_push_N
        if min_N > 0 and abs(self.surge_sent) >= 2 * min_N:
            headroom_Nm = (abs(self.surge_sent) / 2 - min_N) * 2 * self.plan.yaw_arm_m
            if abs(torque) <= headroom_Nm:
                yaw_pulse.reset()
                wanted = torque
            else:
                wanted = yaw_pulse(now, torque)
        else:
            wanted = yaw_pulse(now, torque)
        self.yaw_sent = self.yaw_sign * wanted
        if surge or self.surge_sent or self.mode not in self.sign_check_phases:
            self.sign_history.clear()  # a forward push on T1 and T2 can turn it too: judge turns alone
        else:
            self._check_yaw_sign(now, wanted)
        self.heave_sent = 0.0  # the lift's sum is kept for the next burst
        # Body X forward, Z down: a positive buoyancy needs a downward (positive Z) push.
        return np.array([self.surge_sent, 0.0, self.plan.buoyancy_N, 0, 0, self.yaw_sent])

    def _check_yaw_sign(self, now, wanted):
        """Flip yaw_sign when the turning pushes sent turn the vehicle the other way."""
        plan = self._yaw_plan
        history = self.sign_history
        history.append((now, wanted, self.rate))
        while history and now - history[0][0] > plan.sign_window_s:
            history.popleft()
        if not plan.check_yaw_sign or len(history) < 10 or now - history[0][0] < 0.8 * plan.sign_window_s:
            return
        impulse = sum(w * (b[0] - a[0]) for a, b in zip(history, list(history)[1:]) for w in (a[1],))
        change = history[-1][2] - history[0][2]
        if abs(impulse) > plan.sign_impulse_Nms and change * impulse < 0 \
                and abs(change) > math.radians(plan.sign_dps):
            self.yaw_sign = -self.yaw_sign
            self.sign_flips += 1
            self.yaw_integral = 0.0
            history.clear()
            self.reason = (f"turning push had the wrong sign (turn rate moved {math.degrees(change):+.0f} deg/s "
                           f"against it): yaw sign now {self.yaw_sign:+.0f}")
            print(f"WARNING: {self.reason}. Check the T1 and T2 wiring; --yaw-sign "
                  f"{self.yaw_sign:+.0f} sets it from the start.", flush=True)

    def _vertical(self, now, down_N):
        """Level and heave on T3-T5 alone; T1 and T2 off, so the vehicle coasts in yaw."""
        stab = self.stab
        stab.healthy[:] = False
        stab.healthy[list(VERTICAL_THRUSTERS)] = True
        stab.control_yaw = False
        stab.target = Target(yaw=stab.attitude.yaw, hold_yaw=False)
        self.yaw_integral = 0.0
        self.rate_ref = self.yaw_torque = 0.0
        self.last_control = now
        self.surge, self.heave = 0.0, down_N
        self.yaw_sent = self.surge_sent = 0.0
        self._check_yaw_sign(now, 0.0)  # no turning push while it heaves
        self.heave_sent = self.heave_pulse(now, down_N + self.plan.buoyancy_N)
        return np.array([0.0, 0.0, self.heave_sent, 0, 0, 0])

    # Phases ------------------------------------------------------------------------------

    def _control(self, now):
        plan = self.plan
        self._measure_rate(now)
        if now - self.last_message_at > plan.vision_gap_s and self.mode not in self.committed_phases:
            # Camera gap: hold level and still, then carry on with the same phase when frames come back.
            if self.paused is None:
                print("paused: no camera frames: holding still until they come back", flush=True)
                self.paused = "no camera frames"
            self.mode_since += now - (self.last_control or now)  # the phase's clock waits too
            extra = self._horizontal(now, 0.0, 0.0)
            self.controlling = True
            percents, self.last_info = self.stab.step(now, control_position=False, extra_wrench=extra)
            return percents
        if self.paused == "no camera frames":
            print("resumed: camera frames back", flush=True)
            self.paused = None
        elapsed = now - self.mode_since
        yaw = self.stab.attitude.yaw
        if self.mode == SCAN:
            extra = self._scan(now, yaw)
        elif self.mode == SINK:
            if elapsed >= plan.sink_s:
                offset = self.scan_offset  # unwrapped: the next set sweeps back across the front
                self._start_scan(now, self.scan_centre, self.scan_first_side, 0.0,
                                 f"sweep set {self.sweeps_done + 1} after sinking")
                self.scan_offset = offset
                extra = self._horizontal(now, 0.0, 0.0)
            else:
                extra = self._vertical(now, plan.sink_N)
        elif self.mode in self.approach_phases:
            extra = self._approach(now, yaw)
        elif self.mode == LOST:
            if elapsed >= plan.lost_hold_s:
                side = 1.0 if self.sighting is None or self.sighting.bearing >= 0 else -1.0
                centre = self.goal_yaw if self.goal_yaw is not None else yaw
                self._start_scan(now, centre, side, 0.0, "statue lost: sweeping around where it was, "
                                                         f"first to {'starboard' if side > 0 else 'port'}")
            extra = self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)
        elif self.mode == TOUCH:
            if elapsed >= plan.touch_s:
                self.touched = True
                self._enter(BACK_OFF, now, f"touched: coasting {plan.coast_s:g} s, then backing off")
                extra = self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)
            else:
                extra = self._horizontal(now, self._heading_rate(self.goal_yaw), plan.touch_N)
        elif self.mode == BACK_OFF:
            if elapsed >= plan.coast_s + plan.back_s:
                self._enter(DONE, now, "touched the statue and backed off")
                return self._idle(now)
            # Coast first: the forward drift dies down before the push the other way.
            surge = 0.0 if elapsed < plan.coast_s else -plan.back_N
            extra = self._horizontal(now, self._heading_rate(self.goal_yaw), surge)
        if self.mode not in self.active_phases:
            return self._idle(now)
        self.controlling = True
        percents, self.last_info = self.stab.step(now, control_position=False, extra_wrench=extra)
        return percents

    def _scan(self, now, yaw):
        """Look ahead, then sweep left and right around the centre heading, wider each leg."""
        plan = self.plan
        self.scan_offset += wrap_pi(yaw - self.scan_last_yaw)
        self.scan_last_yaw = yaw
        if self.scan_stage == "look":
            if now - self.scan_stage_since < self.look_s:
                return self._horizontal(now, 0.0, 0.0)
            self.scan_stage, self.scan_stage_since = "sweep", now
        side, width = self._leg_goal()
        if self.scan_stage == "sweep":
            if self._lift_due(now):
                return self._vertical(now, -plan.scan_lift_N)
            if self.scan_offset * side >= width:
                self.scan_stage, self.scan_stage_since = "stop", now  # end of this leg
            else:
                return self._horizontal(now, side * math.radians(plan.scan_rate_dps), 0.0)
        # stop: let the turn die down before turning back
        if not (self._stopped(now) or now - self.scan_stage_since >= self.scan_yaw.stop_max_s):
            return self._horizontal(now, 0.0, 0.0)
        self.leg += 1
        if self.leg >= 2 * len(self._sweep_widths()):
            self.sweeps_done += 1
            self.leg = 0
            if self.sinks < plan.max_sinks:
                self.sinks += 1
                self._enter(SINK, now, f"sweep set {self.sweeps_done} found nothing: sinking {plan.sink_s:g} s")
                return self._vertical(now, plan.sink_N)
            self.reason = f"sweep set {self.sweeps_done} found nothing: sweeping again"
        self.scan_stage, self.scan_stage_since = "sweep", now
        side, _ = self._leg_goal()
        return self._horizontal(now, side * math.radians(plan.scan_rate_dps), 0.0)

    def _approach(self, now, yaw):
        plan = self.plan
        s = self.sighting
        if s is None or now - s.t > plan.lost_s:  # s.t is the frame's time.monotonic(), controlsd's clock
            self.heaving_since = None
            self._enter(LOST, now, "statue out of view: holding heading")
            return self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)
        elevation = s.elevation
        height_limit = math.radians(plan.heave_stop_deg)
        edges = set(s.clipped)
        vertical_edges = edges & {"top", "bottom"}
        close = s.fill >= plan.touch_fill or {"left", "right"} <= edges
        align_height = close or bool(vertical_edges)
        rate_ref = self._heading_rate(self.goal_yaw)
        if align_height:
            if not self.seen[-1]:
                self.heaving_since = None
                self.surge_pulse.reset()
                return self._horizontal(now, rate_ref, 0.0)
            if len(vertical_edges) == 2:
                # Back up until the camera shows an end of the statue that can guide heave.
                self.heaving_since = None
                if self.surge > 0.0:
                    self.surge_pulse.reset()
                return self._horizontal(now, rate_ref, -plan.back_N)
            if not vertical_edges and abs(elevation) < height_limit:
                self.heaving_since = None
                self._enter(TOUCH, now, f"statue fills {s.fill:.0%} of the frame and is vertically aligned: touching")
                return self._horizontal(now, rate_ref, plan.touch_N)
            # A single clipped edge shows which way to heave even when the visible centre looks aligned.
            if "top" in vertical_edges:
                elevation = min(elevation, -height_limit)
            elif "bottom" in vertical_edges:
                elevation = max(elevation, height_limit)
            self.surge_pulse.reset()
        heading_ok = abs(wrap_pi(self.goal_yaw - yaw)) < math.radians(2 * plan.align_deg)
        if (self.heaving_since is None and heading_ok and now >= self.heave_rest_until
                and (align_height or abs(elevation) > math.radians(plan.heave_start_deg))):
            self.heaving_since = now
        if self.heaving_since is not None:
            if abs(elevation) < height_limit or now - self.heaving_since > plan.heave_max_s:
                self.heaving_since = None
                self.heave_rest_until = now + plan.heave_rest_s  # T1 and T2 put the heading right
            else:
                scale = min(1.0, abs(elevation) / math.radians(2 * plan.heave_start_deg))
                base = plan.heave_up_N if elevation < 0 else plan.heave_N
                mag = base * max(0.75, scale)
                min_cont = 3 * plan.min_push_N
                if base >= min_cont:
                    mag = max(mag, min_cont)
                return self._vertical(now, math.copysign(mag, elevation))
        error = abs(wrap_pi(self.goal_yaw - yaw))
        surge = 0.0
        if not align_height and not self.braking and abs(self.rate) < math.radians(plan.surge_max_rate_dps):
            surge = plan.surge_N * min(1.0, max(0.0, 2.0 - 2.0 * error / math.radians(plan.align_deg)))
            surge *= 1.0 - 0.3 * min(1.0, s.fill / plan.touch_fill)  # slower as it grows in the frame
        return self._horizontal(now, rate_ref, surge)

    def _idle(self, now):
        self.controlling = False
        self.surge = self.heave = self.yaw_torque = 0.0
        return self.stab.idle(now)
