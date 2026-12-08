"""Find the Testudo statue with the AI camera, steer to it and touch it: controlsd --mode statue.

The camera runner sends each frame's statue tracks (runtime/vision_link.py). This mission turns them into a
heading and a depth correction. It never uses the sonars. Phases:

    WAIT_VISION  thrusters off until the first camera frame: the network takes ~45 s to load after boot.
                 Keep the vehicle out of the water; the video starts here.
    START_DELAY  camera recording: time to put the vehicle in the water, thrusters off
    SURFACE_CAL  still: gyro bias and level, thrusters off. Navigation starts after it; run_s counts from here.
    SCAN         hold level; turn 20 deg at 4 deg/s, stop, hold still 2 s for the camera, repeat.
                 After each full turn with nothing seen, SINK.
    SINK         level, push down gently for a few seconds on T3-T5, then SCAN again
    APPROACH     turn toward the statue at up to 4 deg/s; push forward gently on T1 and T2 only when it is
                 near the image centre and the vehicle is not turning. When it sits well above or below the
                 centre, stop and heave on T3-T5 until it is centred.
    LOST         statue not seen for a moment: hold the heading, then SCAN toward the side it was last seen
    TOUCH        it fills the frame: a gentle forward push for a few seconds, vision ignored
    BACK_OFF     coast with the thrusters off, then a gentle reverse push, then DONE

Turning is a rate loop on the gyro, not a heading target: the vehicle is light in yaw and coasts for seconds
after a push, so chasing a heading spun it at 30-77 deg/s in the 2026-12-08 tank run. A turn the other way
always waits until the current turn has stopped. Turning faster than 15 deg/s for 2 s stops the run.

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
    run_s: float = 300.0  # navigation time: from the end of the still period to giving up
    vision_wait_s: float = 300.0  # from arming to the first camera frame (a first load can take minutes)
    vision_gap_s: float = 2.0  # no message this long while moving: stop
    focal_px: float = 1283.0  # at 1280 wide: the 965 px lens value times 1.33 for water behind a flat port
    # Turning. Yaw is light and barely damped: on 2026-12-07 a 0.1 N push on T1 and T2 for 2 s reached
    # 32-44 deg/s and the vehicle coasted at 11-14 deg/s after it. So the mission sets the turn rate from the
    # gyro, with a small torque, and stops the turn before it reverses.
    max_rate_dps: float = 4.0
    yaw_kp_Nm_per_rad_s: float = 0.15
    yaw_ki_Nm_per_rad: float = 0.05
    yaw_integral_Nm: float = 0.006
    max_yaw_torque_Nm: float = 0.012  # 0.058 N on each of T1 and T2
    brake_torque_Nm: float = 0.02  # when it turns faster than wanted or the wrong way
    heading_gain: float = 0.5  # deg/s of turn per degree of heading error
    heading_deadband_deg: float = 1.5
    stopped_dps: float = 0.75  # slower than this counts as stopped
    stopped_hold_s: float = 0.5
    spin_abort_dps: float = 15.0
    spin_abort_s: float = 2.0
    # Scan: turn a step, stop, look, repeat. The camera sees 53 deg across, so 20 deg steps overlap.
    scan_step_deg: float = 20.0
    scan_look_s: float = 2.0  # about 11 frames at the 5.7 FPS the Pi recorded on 2026-12-08
    scan_turns: int = 3
    sink_N: float = 0.15
    sink_s: float = 3.0
    confirm_frames: int = 3  # of the last 5 messages, before a scan turns toward a sighting
    lost_s: float = 1.5
    lost_hold_s: float = 3.0
    surge_N: float = 0.12  # T1 and T2 together
    align_deg: float = 6.0  # no forward push past this heading error
    surge_max_rate_dps: float = 2.0  # nor while turning faster than this
    heave_start_deg: float = 10.0  # statue this far above or below the centre: stop and heave
    heave_stop_deg: float = 4.0
    heave_N: float = 0.12
    heave_max_s: float = 4.0
    touch_fill: float = 0.8  # statue box height over frame height: about 0.3 m from a 25 cm statue
    touch_N: float = 0.15
    touch_s: float = 8.0  # no sensor feels the contact: push this long; 0.15 N is the weight of 15 g
    coast_s: float = 3.0  # thrusters off between the forward touch and the reverse push
    back_N: float = 0.15
    back_s: float = 4.0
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
        self.scan_stage = None  # "turn", "stop" or "look"
        self.scan_stage_since = 0.0
        self.scan_last_yaw = self.step_start_yaw = None
        self.scan_turned = 0.0
        self.rate_ref = self.rate = self.yaw_torque = 0.0
        self.yaw_integral = 0.0
        self.braking = False
        self.stopped_since = None
        self.spinning_since = None
        self.last_control = None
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
            scans_done=self.scans_done, scan_stage=self.scan_stage, surge_N=round(self.surge, 3),
            heave_N=round(self.heave, 3), heaving=self.heaving_since is not None,
            yaw_rate_dps=round(math.degrees(self.rate), 2), yaw_rate_ref_dps=round(math.degrees(self.rate_ref), 2),
            yaw_torque_Nm=round(self.yaw_torque, 4), braking=self.braking)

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
        self.scan_turned = 0.0
        self.heaving_since = None
        self._scan_stage("stop", now)  # stop any turn left from before, then look
        self._enter(SCAN, now, reason)

    def _scan_stage(self, stage, now):
        self.scan_stage, self.scan_stage_since = stage, now
        self.scan_last_yaw = self.step_start_yaw = self.stab.attitude.yaw

    # Turn rate ---------------------------------------------------------------------------

    def _measure_rate(self, now):
        stab = self.stab
        self.rate = float(stab.gyro[2] - stab.attitude.bias[2])  # body Z: positive turns to starboard
        if abs(self.rate) > math.radians(self.plan.spin_abort_dps):
            if self.spinning_since is None:
                self.spinning_since = now
            elif now - self.spinning_since > self.plan.spin_abort_s:
                return (f"turning at {math.degrees(self.rate):+.0f} deg/s for {self.plan.spin_abort_s:g} s: "
                        "thrusters off")
        else:
            self.spinning_since = None
        return None

    def _stopped(self, now):
        """True once the turn rate has stayed under stopped_dps for stopped_hold_s."""
        if abs(self.rate) >= math.radians(self.plan.stopped_dps):
            self.stopped_since = None
            return False
        if self.stopped_since is None:
            self.stopped_since = now
        return now - self.stopped_since >= self.plan.stopped_hold_s

    def _yaw_torque(self, now, rate_ref):
        """Torque about body Z for this turn rate. A turn the other way is stopped first: the vehicle
        coasts for seconds after a push, so reversing at once would overshoot."""
        plan = self.plan
        dt = 0.02 if self.last_control is None else max(0.0, min(0.1, now - self.last_control))
        self.last_control = now
        limit = math.radians(plan.max_rate_dps)
        rate_ref = max(-limit, min(limit, rate_ref))
        moving_other_way = rate_ref * self.rate < 0 and abs(self.rate) >= math.radians(plan.stopped_dps)
        if moving_other_way:
            self.braking = True
        if self.braking:
            rate_ref = 0.0
            if self._stopped(now):
                self.braking = False
        self.rate_ref = rate_ref
        error = rate_ref - self.rate
        if self.braking or abs(self.rate) > limit * 1.5:
            self.yaw_integral = 0.0
            cap = plan.brake_torque_Nm
        else:
            self.yaw_integral += error * dt
            self.yaw_integral = max(-plan.yaw_integral_Nm / plan.yaw_ki_Nm_per_rad,
                                    min(plan.yaw_integral_Nm / plan.yaw_ki_Nm_per_rad, self.yaw_integral))
            cap = plan.max_yaw_torque_Nm
        torque = plan.yaw_kp_Nm_per_rad_s * error + plan.yaw_ki_Nm_per_rad * self.yaw_integral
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
        # Body X forward, Z down: a positive buoyancy needs a downward (positive Z) push.
        return np.array([surge, 0.0, self.plan.buoyancy_N, 0, 0, torque])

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
        return np.array([0.0, 0.0, down_N + self.plan.buoyancy_N, 0, 0, 0])

    # Phases ------------------------------------------------------------------------------

    def _control(self, now):
        plan = self.plan
        fault = self._measure_rate(now)
        if fault:
            self.abort(now, fault)
            return self._idle(now)
        elapsed = now - self.mode_since
        yaw = self.stab.attitude.yaw
        if self.mode == SCAN:
            extra = self._scan(now, yaw)
        elif self.mode == SINK:
            if elapsed >= plan.sink_s:
                direction = self.scan_dir
                if self.sighting is not None and self.seen and self.seen[-1]:
                    direction = 1.0 if wrap_pi(self.goal_yaw - yaw) >= 0 else -1.0
                self._start_scan(now, direction, f"scan {self.scans_done + 1} of {plan.scan_turns}")
                extra = self._horizontal(now, 0.0, 0.0)
            else:
                extra = self._vertical(now, plan.sink_N)
        elif self.mode == APPROACH:
            extra = self._approach(now, yaw)
        elif self.mode == LOST:
            if elapsed >= plan.lost_hold_s:
                side = 1.0 if self.sighting is None or self.sighting.bearing >= 0 else -1.0
                self._start_scan(now, side, "statue lost: scanning toward where it was last seen")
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
        if self.mode not in ACTIVE:
            return self._idle(now)
        self.controlling = True
        percents, self.last_info = self.stab.step(now, control_position=False, extra_wrench=extra)
        return percents

    def _scan(self, now, yaw):
        """Turn scan_step_deg at max_rate_dps, stop, look for scan_look_s, repeat."""
        plan = self.plan
        if self.scan_stage == "turn":
            step = wrap_pi(yaw - self.scan_last_yaw) * self.scan_dir
            self.scan_last_yaw = yaw
            self.scan_turned += max(0.0, step)
            if wrap_pi(yaw - self.step_start_yaw) * self.scan_dir >= math.radians(plan.scan_step_deg):
                self._scan_stage("stop", now)
            else:
                return self._horizontal(now, self.scan_dir * math.radians(plan.max_rate_dps), 0.0)
        if self.scan_stage == "stop":
            if self._stopped(now):
                self._scan_stage("look", now)
            return self._horizontal(now, 0.0, 0.0)
        # look: hold still for the camera
        if now - self.scan_stage_since < plan.scan_look_s:
            return self._horizontal(now, 0.0, 0.0)
        if self.scan_turned >= 2 * math.pi:
            self.scans_done += 1
            if self.scans_done >= plan.scan_turns:
                self._enter(DONE, now, f"statue not found in {plan.scan_turns} turns")
                return None
            self._enter(SINK, now, f"turn {self.scans_done} found nothing: sinking {plan.sink_s:g} s")
            return self._vertical(now, plan.sink_N)
        self._scan_stage("turn", now)
        return self._horizontal(now, self.scan_dir * math.radians(plan.max_rate_dps), 0.0)

    def _approach(self, now, yaw):
        plan = self.plan
        s = self.sighting
        if s is None or now - s.t > plan.lost_s:  # s.t is the frame's time.monotonic(), controlsd's clock
            self.heaving_since = None
            self._enter(LOST, now, "statue out of view: holding heading")
            return self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)
        elevation = s.elevation
        if self.heaving_since is None and abs(elevation) > math.radians(plan.heave_start_deg):
            self.heaving_since = now
        if self.heaving_since is not None:
            if abs(elevation) < math.radians(plan.heave_stop_deg) or now - self.heaving_since > plan.heave_max_s:
                self.heaving_since = None
            else:
                scale = min(1.0, abs(elevation) / math.radians(2 * plan.heave_start_deg))
                return self._vertical(now, math.copysign(plan.heave_N * max(0.5, scale), elevation))
        error = abs(wrap_pi(self.goal_yaw - yaw))
        surge = 0.0
        if not self.braking and abs(self.rate) < math.radians(plan.surge_max_rate_dps):
            surge = plan.surge_N * max(0.0, 1.0 - error / math.radians(plan.align_deg))
            surge *= 1.0 - 0.5 * min(1.0, s.fill / plan.touch_fill)  # slower as it grows in the frame
        return self._horizontal(now, self._heading_rate(self.goal_yaw), surge)

    def _idle(self, now):
        self.controlling = False
        self.surge = self.heave = self.yaw_torque = 0.0
        return self.stab.idle(now)
