"""Pass through the hoop, back up to the start near the surface, then find and touch Testudo:
controlsd --mode hoop-statue.

Three legs in one run, with one camera model (hoop_seg_v2 has the testudo class and the three hoop classes):

    hoop      HoopMission exactly as --mode hoop runs it, from the countdown to the end of the blind pass.
              It also ends this leg when its time limit (--hold-seconds) runs out; the run goes on anyway.
    return    CLIMB  hold the heading with no forward push while climbing climb_s, so it rises clear of the
                     hoop before it moves
              BACK   reverse on T1 and T2, holding the launch heading, until dead reckoning puts it back over
                     the start. It never turns around.
              FACE   turn to the launch heading plus --testudo-heading (default 0: forward again)
              Height: climb_N up on top of the hold through CLIMB, then surface_N up on top of the hold through
              BACK and FACE, so it stays near the surface, above the hoop and the other obstacles. surface_N
              is small: pressed against the surface it lifts about 3 cm3 of hull out of the water, and the
              thrusters stay under.
    statue    StatueApproach's SINK, APPROACH, TOUCH and BACK_OFF with --statue-seconds to find and touch
              it, and a different SCAN: look ahead, then turn counterclockwise (to port, seen from above) in
              scan_step_deg steps at up to scan_step_rate_dps, stopping and looking for scan_pause_s after
              each, full circle after full circle. The 53 deg view overlaps between 25 deg steps, and the
              camera sees still frames at each stop. Each empty circle is followed by a SINK, at most
              max_sinks times, then the steps go on. LOST also steps counterclockwise. A Testudo seen during
              FACE starts APPROACH at once.

Reflections: the camera runner labels left-wall mirror images with the pair rule (reflections.py), and the
statue leg skips tracks labelled reflection, as --mode statue does. That rule leaves images of the water
surface undecided, and this run searches from near the surface. Testudo stands on the floor, at most 0.25 m
tall, and the camera is well above that, so the real statue lies below the level line; its surface image
lies above it. So a track whose bottom edge, levelled with the roll and pitch at the frame's time, is more
than surface_reflection_deg above the level line is dropped as a surface reflection, labels or not.

Dead reckoning: there is no position sensor (the front and side sonars are not trusted), so the distance
along the launch heading comes from the push sent on T1 and T2. The steady speed forward is pass_speed_m_s
per commit_N (0.085 m/s at 0.25 N); in reverse it is reverse_speed_per_N, from the hoop mission's back-up
(about 0.1 m/s at 0.35 N). Both are reached through a first-order lag of m_eff times the forward gain. The
odometer counts from the end of the still period, so the hoop leg's forward runs and back-ups both count.
BACK ends when the odometer is back at zero, or after return_max_s. --return-seconds replaces the odometer
with a fixed time. Sway and drift are not counted, and neither speed has been timed in reverse.

The hold is the push that kept the hoop leg's height: --buoyancy plus the height integral, clipped to
hold_max_N. The climb is timed and not sonar-driven, since the down sonar answers on under 20% of pings and
only the hoop search may use it.

All six thrusters may run at once (control.max_active_thrusters 6), so the return leg heaves while it
reverses and turns. The heave still goes out as pulses, since a push under min_push_N per thruster does not
spin the propellers.
"""

from collections import deque
from dataclasses import dataclass, replace
import math

import numpy as np

from .hoop_mission import HoopMission
from .mathutil import wrap_pi
from .statue_approach import ACTIVE, APPROACH, BACK_OFF, SCAN, TOUCH, ApproachPlan, StatueApproach
from .supervisor import ABORT, DONE

CLIMB, BACK, FACE = "CLIMB", "BACK", "FACE"
RETURN_PHASES = (CLIMB, BACK, FACE)


@dataclass
class ReturnPlan:
    testudo_heading_deg: float = 0.0  # heading to face for the search, from the launch heading, + starboard
    turn_rate_dps: float = 8.0  # the hoop mission's turn rate
    turn_done_deg: float = 4.0  # heading within this and the turn stopped: the turn is done
    turn_max_s: float = 45.0  # 180 deg at 8 deg/s is 23 s
    # Reverse on the way back, T1 and T2 together: about 0.22 m/s by the drag model (1.5 v + 10 v^2 N), at
    # about 54% PWM on each, under their 90% cap. It was 0.25 N, about 0.07 m/s, before 2026-12-10.
    return_N: float = 0.8
    return_s: float = None  # fixed return time; None: dead reckoning
    return_max_s: float = 30.0  # most of the 2.13 m tank even at half the expected speed
    max_return_m: float = 1.7  # the odometer never asks for more than this: the tank is 2.13 m long
    speed_per_N: float = 0.34  # m/s per newton of forward push: pass_speed_m_s / commit_N
    reverse_speed_per_N: float = 0.29  # in reverse: the hoop back-up's 0.1 m/s at 0.35 N; untimed
    scan_step_deg: float = 25.0  # counterclockwise per step of the Testudo scan
    scan_step_rate_dps: float = 12.0  # turn rate during a step
    scan_pause_s: float = 0.5  # still, looking, after each step has stopped
    climb_N: float = 0.12  # up, on top of the hold: about 0.03 m/s against 4 N per m/s of vertical drag
    climb_s: float = 10.0  # about 0.3 m: from near the floor to about 0.5-0.6 m, under the 0.91 m surface
    surface_N: float = 0.03  # up, on top of the hold, after the climb: about 7 mm/s up until the surface
    surface_reflection_deg: float = 2.0  # a statue track wholly this far above the level line is a surface image
    hold_max_N: float = 0.15


class Odometer:
    """Distance along the launch heading from the forward push sent, through a first-order lag."""

    def __init__(self, speed_per_N, tau_s, reverse_speed_per_N=None):
        self.speed_per_N, self.tau_s = speed_per_N, max(tau_s, 1e-3)
        self.reverse_speed_per_N = speed_per_N if reverse_speed_per_N is None else reverse_speed_per_N
        self.axis_yaw = None
        self.speed = self.along = 0.0
        self.last = None

    def start(self, now, axis_yaw):
        self.axis_yaw, self.speed, self.along, self.last = axis_yaw, 0.0, 0.0, now

    def update(self, now, surge_N, yaw):
        if self.axis_yaw is None:
            return
        dt = 0.0 if self.last is None else max(0.0, min(0.1, now - self.last))
        self.last = now
        gain = self.speed_per_N if surge_N >= 0 else self.reverse_speed_per_N
        self.speed += (gain * surge_N - self.speed) * min(1.0, dt / self.tau_s)
        self.along += self.speed * math.cos(wrap_pi(yaw - self.axis_yaw)) * dt


class ReturnThenStatue(StatueApproach):
    """The return leg, then the statue mission's search and touch. begin() starts it mid-run."""

    active_phases = ACTIVE + RETURN_PHASES
    committed_phases = (TOUCH, BACK_OFF) + RETURN_PHASES  # no camera pause and no time limit on the way back
    sign_check_phases = ()  # the yaw sign is known (--yaw-sign); the check flipped it wrongly on 2026-12-09

    def __init__(self, stabilizer, vision, plan, back=None, odometer=None):
        super().__init__(stabilizer, vision, plan)
        self.back = back or ReturnPlan()
        self.odometer = odometer
        p = self.plan
        # The hoop mission's gentler turn for the return phases
        self.return_yaw = replace(p, max_rate_dps=self.back.turn_rate_dps, max_yaw_torque_Nm=0.024,
                                  brake_torque_Nm=0.026)
        self.hold_N = 0.0
        self.climb_until = None
        self.launch_yaw = self.testudo_yaw = None
        self.return_distance_m = None
        self.return_until = self.return_target = None
        self.tilts = deque()  # (time, roll, pitch), for levelling camera angles at the frame's time
        self.surface_rejects = 0
        self.spin_turned = 0.0  # rad turned counterclockwise by the scan steps, over the whole search
        self.step_goal = 0.0  # spin_turned at which the current step ends
        self.steps = self.circles = 0
        p = self.plan
        # Steps turn faster than the statue sweep's 5 deg/s, with the hoop return's torque caps
        self.step_yaw = replace(self.scan_yaw, max_rate_dps=self.back.scan_step_rate_dps, max_yaw_torque_Nm=0.024,
                                brake_torque_Nm=0.026, stopped_dps=2.0, stopped_hold_s=0.3, stop_max_s=2.0)

    def begin(self, now, launch_yaw, hold_N, reason):
        """Take over from the hoop leg: the camera is running and the vehicle settled long ago."""
        b = self.back
        self.launch_yaw = launch_yaw
        self.testudo_yaw = wrap_pi(launch_yaw + math.radians(b.testudo_heading_deg))
        self.hold_N = float(np.clip(hold_N, -b.hold_max_N, b.hold_max_N))
        self.plan = replace(self.plan, buoyancy_N=self.hold_N)  # the statue phases hold height with it too
        self.climb_until = now + b.climb_s
        self.first_message_at = self.last_message_at = now
        self.navigation_started_at = now  # restarted when the search starts
        self.goal_yaw = None
        self._enter(CLIMB, now, reason + f"; climbing {b.climb_s:g} s before backing up "
                                         f"(hold {self.hold_N:+.3f} N, + down)")
        print(f"return leg: hold {self.hold_N:+.3f} N (+ down), climbing {b.climb_N:g} N for {b.climb_s:g} s, "
              f"then {b.surface_N:g} N up to stay near the surface while it backs up to the start "
              f"and faces {b.testudo_heading_deg:+g} deg from the launch heading",
              flush=True)

    # Turn rate: the gentler plan in the return phases ----------------------------------

    @property
    def _yaw_plan(self):
        if self.mode in RETURN_PHASES:
            return self.return_yaw
        return self.step_yaw if self.mode == SCAN else super()._yaw_plan

    def _turn_rate(self, goal):
        error = wrap_pi(goal - self.stab.attitude.yaw)
        if abs(error) < math.radians(1.0):
            return 0.0
        limit = math.radians(self.back.turn_rate_dps)
        return max(-limit, min(limit, self.plan.heading_gain * error))

    def _climbing(self, now):
        return self.climb_until is not None and now < self.climb_until

    def _vertical_push(self, now):
        """+ down: the hold, less the climb push while the climb lasts, then less the push that keeps it
        near the surface."""
        return self.hold_N - (self.back.climb_N if self._climbing(now) else self.back.surface_N)

    def _move(self, now, goal, surge):
        """Turn toward goal and push forward or back on T1 and T2, with the vertical push on T3-T5 at the same
        time."""
        extra = self._horizontal(now, self._turn_rate(goal), surge)
        self.heave = self._vertical_push(now)
        self.heave_sent = self.heave_pulse(now, self.heave)
        extra[2] = self.heave_sent
        return extra

    def _turned(self, now, goal):
        return (abs(wrap_pi(goal - self.stab.attitude.yaw)) < math.radians(self.back.turn_done_deg)
                and self._stopped(now))

    # Phases ----------------------------------------------------------------------------

    def _control(self, now):
        if self.mode not in RETURN_PHASES:
            return super()._control(now)
        self._measure_rate(now)
        extra = self._return_step(now)
        if self.mode not in self.active_phases:
            return self._idle(now)
        self.controlling = True
        percents, self.last_info = self.stab.step(now, control_position=False, extra_wrench=extra)
        return percents

    def _return_step(self, now):
        b = self.back
        if self.mode == CLIMB:
            if self._climbing(now):
                return self._move(now, self.launch_yaw, 0.0)
            self._start_return(now)
        if self.mode == BACK:
            if self._returned(now):
                self._enter(FACE, now, f"back at the start (odometer {self._along():+.2f} m): facing "
                                       f"{math.degrees(self.testudo_yaw):.0f} deg to look for Testudo")
            else:
                error = abs(wrap_pi(self.launch_yaw - self.stab.attitude.yaw))
                surge = b.return_N * min(1.0, max(0.0, 2.0 - 2.0 * error / math.radians(self.plan.align_deg)))
                return self._move(now, self.launch_yaw, -surge)
        # FACE
        if self._turned(now, self.testudo_yaw) or now - self.mode_since >= b.turn_max_s:
            return self._start_search(now, "facing forward again: looking ahead, then stepping counterclockwise "
                                           f"{self.back.scan_step_deg:g} deg at a time")
        return self._move(now, self.testudo_yaw, 0.0)

    def _along(self):
        return 0.0 if self.odometer is None else self.odometer.along

    def _start_return(self, now):
        b = self.back
        if b.return_s is not None:
            self.return_distance_m = self.return_target = None
            self.return_until = now + b.return_s
            how = f"for {b.return_s:g} s"
        else:
            # Back by what the odometer read out from the start, at most max_return_m
            self.return_distance_m = float(np.clip(self._along(), 0.0, b.max_return_m))
            self.return_target = self._along() - self.return_distance_m
            speed = max(b.speed_per_N * b.return_N, 1e-3)
            self.return_until = now + min(b.return_max_s, 1.5 * self.return_distance_m / speed + 5.0)
            how = f"about {self.return_distance_m:.2f} m by dead reckoning"
        self._enter(BACK, now, f"climbed: backing up to the start, {how}, near the surface")

    def _returned(self, now):
        if now >= self.return_until:
            return True
        return self.return_target is not None and self._along() <= self.return_target

    def _start_search(self, now, reason):
        self.navigation_started_at = now
        self.lift_next = None
        self._start_scan(now, self.stab.attitude.yaw, 1.0, self.plan.look_ahead_s,
                         reason + f"; navigating for up to {self.plan.run_s:g} s")
        return self._horizontal(now, 0.0, 0.0)

    # Scan: counterclockwise steps, full circle after full circle ----------------------

    def _scan(self, now, yaw):
        """Look ahead, then step: turn scan_step_deg counterclockwise, stop, look scan_pause_s, repeat."""
        b, plan = self.back, self.plan
        self.spin_turned -= wrap_pi(yaw - self.scan_last_yaw)  # turning to port is counterclockwise from above
        self.scan_last_yaw = yaw
        if self.scan_stage == "look":
            if now - self.scan_stage_since < self.look_s:
                return self._horizontal(now, 0.0, 0.0)
            self._next_step(now)
        if self.scan_stage == "sweep":
            if self.spin_turned < self.step_goal:
                return self._horizontal(now, -math.radians(b.scan_step_rate_dps), 0.0)
            self.scan_stage, self.scan_stage_since = "stop", now
        if self.scan_stage == "stop":
            if not (self._stopped(now) or now - self.scan_stage_since >= self.step_yaw.stop_max_s):
                return self._horizontal(now, 0.0, 0.0)  # brake: the vehicle coasts after a turn
            self.scan_stage, self.scan_stage_since = "pause", now
        if now - self.scan_stage_since < b.scan_pause_s:  # pause: still frames for the camera
            return self._horizontal(now, 0.0, 0.0)
        circles = int(self.spin_turned // (2 * math.pi))
        if circles > self.circles:
            self.circles = circles
            self.sweeps_done = circles
            if self.sinks < plan.max_sinks:
                self.sinks += 1
                self._enter(SINK, now, f"circle {circles} found no Testudo: sinking {plan.sink_s:g} s")
                return self._vertical(now, plan.sink_N)
            self.reason = f"circle {circles} found no Testudo: stepping on counterclockwise"
        self._next_step(now)
        return self._horizontal(now, -math.radians(b.scan_step_rate_dps), 0.0)

    def _next_step(self, now):
        """The next step ends at the next multiple of scan_step_deg, so coasting past one does not add up."""
        step = math.radians(self.back.scan_step_deg)
        self.step_goal = (math.floor(self.spin_turned / step + 1e-6) + 1) * step
        self.steps += 1
        self.scan_stage, self.scan_stage_since = "sweep", now

    # Surface reflections ---------------------------------------------------------------

    def _remember_heading(self, now):
        super()._remember_heading(now)
        roll, pitch, _ = self.stab.attitude.euler
        self.tilts.append((now, roll, pitch))
        while self.tilts and now - self.tilts[0][0] > 3.0:
            self.tilts.popleft()

    def _tilt_at(self, t):
        if not self.tilts:
            roll, pitch, _ = self.stab.attitude.euler
            return roll, pitch
        _, roll, pitch = min(self.tilts, key=lambda tilt: abs(tilt[0] - t))
        return roll, pitch

    def _on_frame(self, now, message):
        tracks = message.get("tracks", ())
        if tracks:
            width, height = message.get("frame", (1280, 960))
            focal = self.plan.focal_px * width / 1280.0
            roll, pitch = self._tilt_at(float(message["t"]))
            limit = -math.radians(self.back.surface_reflection_deg)
            kept = []
            for track in tracks:
                x0, _, x1, y1 = track["box"]
                if levelled_elevation((x0 + x1) / 2 - width / 2, y1 - height / 2, focal, roll, pitch) < limit:
                    self.surface_rejects += 1  # wholly above the level line: an image of the surface
                else:
                    kept.append(track)
            if len(kept) != len(tracks):
                message = dict(message, tracks=kept)
        super()._on_frame(now, message)

    def _on_sighting(self, now, sighting):
        super()._on_sighting(now, sighting)
        plan = self.plan
        if self.mode == FACE and sum(self.seen) >= min(plan.confirm_frames, self.seen.maxlen):
            self.navigation_started_at = now
            self._enter(APPROACH, now, f"Testudo seen at {math.degrees(sighting.bearing):+.0f} deg while turning "
                                       "to face it: approaching")

    # Log and video -----------------------------------------------------------------------

    def phase_text(self):
        if self.mode not in RETURN_PHASES:
            if self.mode == SCAN:
                what = "look" if self.scan_stage == "look" else (
                    f"step {self.steps} counterclockwise" + ("" if self.scan_stage == "sweep" else f" {self.scan_stage}"))
                return f"SCAN {what}, circle {self.circles + 1}" + (f" | paused: {self.paused}" if self.paused else "")
            return super().phase_text()
        text = self.mode
        if self.climb_until is not None and (self.stab.last_step or 0.0) < self.climb_until:
            text += " climbing"
        if self.surge_sent:
            text += " forward" if self.surge_sent > 0 else " back"
        if self.mode == BACK and self.odometer is not None:
            text += f" | odometer {self.odometer.along:+.2f} m"
        if self.paused:
            text += f" | paused: {self.paused}"
        return text

    def log_fields(self):
        deg = lambda v: None if v is None else round(math.degrees(v), 2)
        now = self.stab.last_step or 0.0
        return dict(super().log_fields(), return_hold_N=round(self.hold_N, 4),
                    climbing=self.climb_until is not None and now < self.climb_until,
                    testudo_yaw_deg=deg(self.testudo_yaw), scan_steps=self.steps, scan_circles=self.circles,
                    scan_turned_deg=round(math.degrees(self.spin_turned), 1),
                    return_distance_m=None if self.return_distance_m is None else round(self.return_distance_m, 3),
                    surface_reflections_dropped=self.surface_rejects)


class HoopThenStatue:
    """controlsd mission: HoopMission, then ReturnThenStatue on the same stabilizer and camera inbox."""

    exit_on_done = True

    def __init__(self, stabilizer, vision, hoop_plan, statue_plan, back=None):
        self.stab = stabilizer
        self.hoop = HoopMission(stabilizer, vision, hoop_plan)
        back = back or ReturnPlan(speed_per_N=hoop_plan.pass_speed_m_s / max(hoop_plan.commit_N, 1e-3))
        tau = stabilizer.params["hydro"]["m_eff"][0] * back.speed_per_N  # m_eff over the drag the speed implies
        self.odometer = Odometer(back.speed_per_N, tau, back.reverse_speed_per_N)
        self.statue = ReturnThenStatue(stabilizer, vision, statue_plan, back, self.odometer)
        self.active = self.hoop
        self.hoop_result = None

    # controlsd reads and sets these on the mission
    @property
    def mode(self):
        return self.active.mode

    @property
    def reason(self):
        return self.active.reason

    @property
    def bench_bias(self):
        return self.hoop.bench_bias

    @bench_bias.setter
    def bench_bias(self, value):
        self.hoop.bench_bias = value

    @property
    def controlling(self):
        return self.active.controlling

    @property
    def last_info(self):
        return self.active.last_info

    def arm(self, now):
        self.active.arm(now)

    def abort(self, now, reason):
        self.active.abort(now, reason)

    def record_imu(self, gyro_rad_s, accel_g):
        self.active.record_imu(gyro_rad_s, accel_g)

    def step(self, now, health):
        mission = self.active
        percents = mission.step(now, health)
        hoop = self.hoop
        if mission is hoop and self.odometer.axis_yaw is None and hoop.launch_yaw is not None:
            self.odometer.start(now, hoop.launch_yaw)
        self.odometer.update(now, mission.surge_sent if mission.controlling else 0.0, self.stab.attitude.yaw)
        if mission is hoop and hoop.mode == DONE:
            self._hand_over(now)
        return percents

    def _hand_over(self, now):
        hoop = self.hoop
        self.hoop_result = hoop.reason
        hold = hoop.plan.buoyancy_N + hoop.height_i
        launch = hoop.launch_yaw if hoop.launch_yaw is not None else self.stab.attitude.yaw
        print(f"hoop leg finished: {hoop.reason}. Odometer {self.odometer.along:+.2f} m along the launch "
              f"heading.", flush=True)
        self.statue.yaw_sign = hoop.yaw_sign
        self.statue.bias_source = hoop.bias_source
        self.statue.headings = hoop.headings  # frame-time heading lookup keeps its history
        self.statue.tilts = hoop.tilts  # and the roll and pitch, for levelling
        self.active = self.statue
        self.statue.begin(now, launch, hold, f"hoop leg done ({hoop.reason})")

    def phase_text(self):
        return self.active.phase_text()

    def log_fields(self):
        fields = self.active.log_fields()
        fields.update(leg="hoop" if self.active is self.hoop else "statue", hoop_result=self.hoop_result,
                      odometer_m=round(self.odometer.along, 3), odometer_speed_m_s=round(self.odometer.speed, 3))
        return fields


def levelled_elevation(dx_px, dy_px, focal_px, roll, pitch):
    """Angle below the level line, rad, of an image point dx_px right and dy_px below the image centre.

    The camera looks along body X, so the ray is rotated by the roll, then the pitch (ZYX, body Z down),
    as HoopMission._level does.
    """
    x, y, z = 1.0, dx_px / focal_px, dy_px / focal_px
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    y, z = cr * y - sr * z, sr * y + cr * z
    x, z = cp * x + sp * z, -sp * x + cp * z
    return math.atan2(z, math.hypot(x, y))


def statue_plan_after_hoop(hoop_plan, run_s, any_statue=False):
    """The statue mission's plan for the third leg: no lift bursts, since it starts near the surface."""
    return replace(ApproachPlan(), run_s=run_s, any_statue=any_statue, focal_px=hoop_plan.focal_px,
                   min_push_N=hoop_plan.min_push_N, yaw_sign=hoop_plan.yaw_sign, check_yaw_sign=False,
                   scan_lift_N=0.0)
