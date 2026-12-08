"""Find the Testudo statue with the AI camera, steer to it and touch it: controlsd --mode statue.

The camera runner sends each frame's statue tracks (runtime/vision_link.py). This mission turns them into a
heading and a depth correction. It never uses the sonars. Phases:

    WAIT_VISION  thrusters off until the first camera frame: the network takes ~45 s to load after boot.
                 Keep the vehicle out of the water; the video starts here.
    START_DELAY  camera recording: time to put the vehicle in the water, thrusters off
    SURFACE_CAL  still: gyro bias and level, thrusters off. Navigation starts after it; run_s counts from here.
    SCAN         hold level and turn slowly on the spot. After each full turn with nothing seen, SINK.
    SINK         level, push down for a few seconds on T3-T5, then SCAN again
    APPROACH     turn toward the statue; push forward on T1 and T2 when it is near the image centre.
                 When it sits well above or below the centre, stop and heave on T3-T5 until it is centred.
    LOST         statue not seen for a moment: hold the heading, then SCAN toward the side it was last seen
    TOUCH        it fills the frame: a gentle forward push for a few seconds, vision ignored
    BACK_OFF     a short reverse push, then DONE with the thrusters off

Turning and pushing forward use T1 and T2 with T3-T5 only for level; heave uses T3-T5 alone. The two never
run together, so the run fits the 3-thrusters-at-once limit.

Which statue: a track marked real (the reflection pair rule decided it) if there is one, otherwise the
largest track not marked as a reflection. A lone statue with no reflection in view stays undecided in the
vision state, so waiting for "confirmed" would never start.

Bearing: the camera is taken to look straight ahead along body X, level, with image right to starboard.
The heading goal is the yaw at the frame's time plus the bearing, so the camera's delay does not make
the vehicle overshoot.
"""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
import math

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
    run_s: float = 180.0  # navigation time: from the end of the still period to giving up
    vision_wait_s: float = 300.0  # from arming to the first camera frame (a first load can take minutes)
    vision_gap_s: float = 2.0  # no message this long while moving: stop
    focal_px: float = 1283.0  # at 1280 wide: the 965 px lens value times 1.33 for water behind a flat port
    scan_rate_dps: float = 15.0
    scan_lead_deg: float = 30.0  # the scan target never runs further than this ahead of the vehicle
    scan_turns: int = 3
    sink_N: float = 0.3
    sink_s: float = 3.0
    confirm_frames: int = 3  # of the last 5 messages, before a scan turns toward a sighting
    lost_s: float = 1.5
    lost_hold_s: float = 2.0
    surge_N: float = 0.3  # T1 and T2 together
    align_deg: float = 12.0  # no forward push past this heading error
    heave_start_deg: float = 10.0  # statue this far above or below the centre: stop and heave
    heave_stop_deg: float = 4.0
    heave_N: float = 0.25
    heave_max_s: float = 4.0
    touch_fill: float = 0.8  # statue box height over frame height: about 0.3 m from a 25 cm statue
    touch_N: float = 0.25
    touch_s: float = 6.0  # no sensor feels the contact: push this long; 0.25 N is the weight of 25 g
    back_N: float = 0.3
    back_s: float = 2.5
    buoyancy_N: float = 0.0  # net buoyancy, positive floats: a steady push down of this much
    max_tilt_deg: float = 45.0
    imu_timeout_s: float = 0.05
    max_overruns: int = 3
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


def pick_statue(message, focal_px):
    """The statue to steer to in one camera message, or None."""
    tracks = [t for t in message.get("tracks", ()) if t.get("label") != "reflection"]
    if not tracks:
        return None
    real = [t for t in tracks if t.get("label") == "real"]
    area = lambda t: max(0.0, t["box"][2] - t["box"][0]) * max(0.0, t["box"][3] - t["box"][1])
    track = max(real or tracks, key=area)
    width, height = message.get("frame", (1280, 960))
    focal = focal_px * width / 1280.0
    x0, y0, x1, y1 = track["box"]
    return Sighting(t=float(message["t"]), track_id=track.get("id", 0), label=track.get("label", ""),
                    bearing=math.atan2((x0 + x1) / 2 - width / 2, focal),
                    elevation=math.atan2((y0 + y1) / 2 - height / 2, focal),
                    fill=(y1 - y0) / height, clipped=tuple(track.get("clipped", ())))


class StatueApproach:
    """Mission for controlsd. `vision` has poll(), returning the camera messages that arrived."""

    exit_on_done = True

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
        self.scan_dir = 1.0
        self.scan_target = self.scan_last_yaw = None
        self.scan_turned = 0.0
        self.scans_done = 0
        self.surge = self.heave = 0.0
        self.touched = False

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
            goal_yaw_deg=deg(self.goal_yaw), scan_turned_deg=round(math.degrees(self.scan_turned), 1),
            scans_done=self.scans_done, surge_N=round(self.surge, 3), heave_N=round(self.heave, 3),
            heaving=self.heaving_since is not None)

    def step(self, now, health):
        plan = self.plan
        if self.mode not in (DISARMED, DONE, ABORT):
            fault = self._check(health)
            if fault:
                self.abort(now, fault)
        self._read_vision(now)
        elapsed = now - self.mode_since
        if self.mode == WAIT_VISION:
            if self.first_message_at is not None:
                self._enter(START_DELAY, now, f"camera recording: put the vehicle in the water now; "
                                              f"navigation starts in {plan.start_delay_s + plan.still_s:g} s")
            elif elapsed >= plan.vision_wait_s:
                self.abort(now, f"no camera frame in {plan.vision_wait_s:g} s: see the -vision.out file")
        elif self.mode == START_DELAY and elapsed >= plan.start_delay_s:
            self.gyro_samples, self.accel_samples = [], []
            self.settle_since = now
            self._enter(SURFACE_CAL, now, "settling: thrusters off, measuring gyro bias")
        elif self.mode == SURFACE_CAL and elapsed >= plan.still_s:
            self._finish_settling(now)
        if self.mode in ACTIVE:
            if now - self.last_message_at > plan.vision_gap_s:
                self.abort(now, f"camera messages stopped for {plan.vision_gap_s:g} s: thrusters off")
            elif now - self.navigation_started_at > plan.run_s and self.mode not in (TOUCH, BACK_OFF):
                self._enter(DONE, now, f"time limit {plan.run_s:g} s: statue not touched")
        self._countdown(now)
        self._remember_heading(now)
        if self.mode not in ACTIVE:
            self.controlling = False
            self.surge = self.heave = 0.0
            return self.stab.idle(now)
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

    def _check(self, health):
        plan = self.plan
        if health.imu_age_s > plan.imu_timeout_s:
            return f"IMU sample {health.imu_age_s * 1000:.0f} ms old"
        if not health.link_ok:
            return "ESP32 link failed"
        if health.overruns_in_row >= plan.max_overruns:
            return "control loop overran"
        if health.enclosure_pressure_rise_hPa > plan.max_pressure_rise_hPa:
            return "enclosure pressure rose: possible leak"
        roll, pitch, _ = self.stab.attitude.euler
        if max(abs(roll), abs(pitch)) > math.radians(plan.max_tilt_deg):
            return f"tilt {math.degrees(max(abs(roll), abs(pitch))):.0f} deg"
        return None

    def _finish_settling(self, now):
        moving = len(self.gyro_samples) > 10 and np.max(np.std(self.gyro_samples, axis=0)) > STILL_GYRO_STD
        if moving and now - self.settle_since < MAX_SETTLE_S:
            self.gyro_samples, self.accel_samples = [], []
            self._enter(SURFACE_CAL, now, "moving: waiting for it to settle")
            return
        if len(self.gyro_samples) > 10:
            self.stab.attitude.bias = np.mean(self.gyro_samples, axis=0)
            self.stab.attitude.initialize(np.mean(self.accel_samples, axis=0), self.stab.attitude.yaw)
        stab = self.stab
        stab.reset_control()
        stab.cancel_buoyancy_force = False
        stab.buoyancy_feedforward = bool(stab.params["hydro"].get("verified"))
        self.headings.clear()
        self.navigation_started_at = now
        self._start_scan(now, self.scan_dir, f"settled; navigating for up to {self.plan.run_s:g} s" +
                         (f" (still moving after {MAX_SETTLE_S:g} s; bias taken anyway)" if moving else ""))

    # Vision ------------------------------------------------------------------------------

    def _read_vision(self, now):
        for message in self.vision.poll():
            if self.first_message_at is None:
                self.first_message_at = now
            self.last_message_at = now
            self.messages += 1
            sighting = pick_statue(message, self.plan.focal_px)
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
        if self.mode == APPROACH:
            edges = set(sighting.clipped)
            if (sighting.fill >= plan.touch_fill or {"top", "bottom"} <= edges or {"left", "right"} <= edges):
                self.heaving_since = None
                self._enter(TOUCH, now, f"statue fills {sighting.fill:.0%} of the frame: touching")

    # Control -----------------------------------------------------------------------------

    def _start_scan(self, now, direction, reason):
        self.scan_dir = direction
        self.scan_target = self.scan_last_yaw = self.stab.attitude.yaw
        self.scan_turned = 0.0
        self.heaving_since = None
        self._enter(SCAN, now, reason)

    def _horizontal(self, yaw, surge):
        stab = self.stab
        stab.healthy[:] = True
        stab.control_yaw = True
        stab.target = Target(yaw=yaw, hold_yaw=True)
        self.surge, self.heave = surge, 0.0
        # Body X forward, Z down: a positive buoyancy needs a downward (positive Z) push.
        return np.array([surge, 0.0, self.plan.buoyancy_N, 0, 0, 0])

    def _vertical(self, down_N):
        stab = self.stab
        stab.healthy[:] = False
        stab.healthy[list(VERTICAL_THRUSTERS)] = True
        stab.control_yaw = False
        stab.target = Target(yaw=stab.attitude.yaw, hold_yaw=False)
        self.surge, self.heave = 0.0, down_N
        return np.array([0.0, 0.0, down_N + self.plan.buoyancy_N, 0, 0, 0])

    def _control(self, now):
        plan = self.plan
        elapsed = now - self.mode_since
        yaw = self.stab.attitude.yaw
        extra = None
        if self.mode == SCAN:
            step = wrap_pi(yaw - self.scan_last_yaw)
            self.scan_last_yaw = yaw
            self.scan_turned += step * self.scan_dir if step * self.scan_dir > 0 else 0.0
            dt = 0.02 if self.stab.last_step is None else min(0.1, now - self.stab.last_step)
            self.scan_target = self.scan_target + self.scan_dir * math.radians(plan.scan_rate_dps) * dt
            lead = wrap_pi(self.scan_target - yaw) * self.scan_dir
            if lead > math.radians(plan.scan_lead_deg):
                self.scan_target = yaw + self.scan_dir * math.radians(plan.scan_lead_deg)
            if self.scan_turned >= 2 * math.pi:
                self.scans_done += 1
                if self.scans_done >= plan.scan_turns:
                    self._enter(DONE, now, f"statue not found in {plan.scan_turns} turns")
                    return self._idle(now)
                self._enter(SINK, now, f"turn {self.scans_done} found nothing: sinking {plan.sink_s:g} s")
                extra = self._vertical(plan.sink_N)
            else:
                extra = self._horizontal(wrap_pi(self.scan_target), 0.0)
        elif self.mode == SINK:
            if elapsed >= plan.sink_s:
                direction = self.scan_dir
                if self.sighting is not None and self.seen and self.seen[-1]:
                    direction = 1.0 if wrap_pi(self.goal_yaw - yaw) >= 0 else -1.0
                self._start_scan(now, direction, f"scan {self.scans_done + 1} of {plan.scan_turns}")
                extra = self._horizontal(yaw, 0.0)
            else:
                extra = self._vertical(plan.sink_N)
        elif self.mode == APPROACH:
            extra = self._approach(now, yaw)
        elif self.mode == LOST:
            if elapsed >= plan.lost_hold_s:
                side = 1.0 if self.sighting is None or self.sighting.bearing >= 0 else -1.0
                self._start_scan(now, side, "statue lost: scanning toward where it was last seen")
            extra = self._horizontal(self.goal_yaw if self.goal_yaw is not None else yaw, 0.0)
        elif self.mode == TOUCH:
            if elapsed >= plan.touch_s:
                self.touched = True
                self._enter(BACK_OFF, now, "touched: backing off")
                extra = self._horizontal(self.goal_yaw, -plan.back_N)
            else:
                extra = self._horizontal(self.goal_yaw, plan.touch_N)
        elif self.mode == BACK_OFF:
            if elapsed >= plan.back_s:
                self._enter(DONE, now, "touched the statue and backed off")
                return self._idle(now)
            extra = self._horizontal(self.goal_yaw, -plan.back_N)
        if self.mode not in ACTIVE:
            return self._idle(now)
        self.controlling = True
        percents, self.last_info = self.stab.step(now, control_position=False, extra_wrench=extra)
        return percents

    def _approach(self, now, yaw):
        plan = self.plan
        s = self.sighting
        if s is None or now - s.t > plan.lost_s:  # s.t is the frame's time.monotonic(), controlsd's clock
            self.heaving_since = None
            self._enter(LOST, now, "statue out of view: holding heading")
            return self._horizontal(self.goal_yaw if self.goal_yaw is not None else yaw, 0.0)
        elevation = s.elevation
        if self.heaving_since is None and abs(elevation) > math.radians(plan.heave_start_deg):
            self.heaving_since = now
        if self.heaving_since is not None:
            if abs(elevation) < math.radians(plan.heave_stop_deg) or now - self.heaving_since > plan.heave_max_s:
                self.heaving_since = None
            else:
                scale = min(1.0, abs(elevation) / math.radians(2 * plan.heave_start_deg))
                return self._vertical(math.copysign(plan.heave_N * max(0.4, scale), elevation))
        error = abs(wrap_pi(self.goal_yaw - yaw))
        surge = plan.surge_N * max(0.0, 1.0 - error / math.radians(plan.align_deg))
        # Slow down as it grows in the frame.
        surge *= 1.0 - 0.5 * min(1.0, s.fill / plan.touch_fill)
        return self._horizontal(self.goal_yaw, surge)

    def _idle(self, now):
        self.controlling = False
        self.surge = self.heave = 0.0
        return self.stab.idle(now)
