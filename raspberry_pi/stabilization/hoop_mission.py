"""Find the hoop, line up with its axis and pass through it: controlsd --mode hoop.

It steers the way the statue mission does, on where the hoop sits in the image and how big it looks, with
the same gyro rate loop, heave bursts and pulses (statue_approach.py). It never needs the hoop's position in
metres. The camera runner sends a 2D hoop target per frame (underwater_vision/hoop_target.py): the opening's
centre, the outline's size and the rim parallax. It never uses the sonars. Phases after the still period:

    DESCEND   push down on T3-T5 for descend_s: the hoop stands on the tank floor, its opening centre
              about 0.15 m up. No lift bursts in this mission.
    SCAN      look ahead along the launch heading, then one sweep of +-40 deg around it.
    BACK_UP   the sweep saw nothing: reverse along the launch heading for backup_s (about 0.4 m) to
              see more of the tank, then SCAN again. After max_backups it sweeps +-60, +-120 deg in place.
    POINT     at once: turn to keep the opening centred, close in to the stand-off size or back off
              when nearer, and sway gently on T6 toward the hoop's axis line (PD on the distance off it).
              It commits once pointed, level and on the axis line at the stand-off, on 3 frames in a row.
    COMMIT    forward on T1 and T2, turning to keep the opening centred (pure pursuit).
    BLIND     the hoop fills the frame: forward on the last heading for a time from the last range,
              then DONE. Camera gaps and the time limit do not stop it.

Height (_height_push) is gentle and keeps the vehicle low, since the hoop always stands on the floor. With
the hoop in view (POINT) it is a PD push toward level with the opening; while searching it
is a PD push toward scan_height_m on an accepted down sonar height, or a light sink with none. Both add the
hold: --buoyancy and a slow integral of the error, which learns the push that holds height
on a vehicle that floats one run and sinks the next. The hold goes out in full and the correction on top of
it is clipped to height_down_N down and height_up_N up; the sum goes out as heave pulses between the turning
and forward pushes, so the turn never stops.
A down sonar height under floor_guard_m allows no downward push. COMMIT and BLIND never push up: they send
only the learned hold, and only when it pushes down.
    BACK_OUT  the hoop was lost while close but before it filled the frame: reverse until it is back.
    LOST      lost from further away: hold the heading, then sweep around where it was.

The hoop axis heading starts as the heading at the end of the still period, since the vehicle is put in
the water roughly facing the hoop. An unclipped opening with rim parallax gives its own estimate: a camera
x to starboard of the axis line sees the hoop at asin(x / range) to port of the axis. Several mutually
consistent estimates replace the launch heading. Without that agreement, the launch heading is only
used for sideways corrections when it is close to the current line of sight.

The down sonar, when it gives a reading that passes sonar_height.py's checks, sets the search height (above)
and stops DESCEND early once the vehicle is at the search height. Every down sonar reading in the run also
updates the shortest distance to the floor seen, printed at the end and logged as down_sonar_min_m.

Turning and forward use T1 and T2, heave T3-T5, and sway T6 with T3 and T4 holding roll. Only one of the
three runs at a time, so the run keeps to 3 thrusters at once. The height trim, plus --buoyancy, goes out as
short heave pulses between the turning and forward pushes in every phase.
"""

from collections import deque
from dataclasses import dataclass, replace
import math

import numpy as np

from .mathutil import wrap_pi
from .sonar_height import SonarHeight, SonarHeightConfig
from .statue_approach import LOST, SCAN, ApproachPlan, Pulser, StatueApproach
from .supervisor import ABORT, DONE

DESCEND, POINT, COMMIT, BLIND, BACK_OUT, BACK_UP = (
    "DESCEND", "POINT", "COMMIT", "BLIND", "BACK_OUT", "BACK_UP")
HOOP_RADIUS_M = 0.1524
DOWN_SONAR = 2  # sonar role index: front, left, down


@dataclass
class HoopPlan(ApproachPlan):
    sweep_deg: tuple = (40.0,)  # one pass each way, about 35 s: with 53 deg of view it covers +-66 deg
    final_sweep_deg: tuple = (60.0, 120.0)  # once the back-ups are used up, wider, in place
    scan_lift_N: float = 0.0  # the hoop is on the floor: no lift while sweeping
    max_sinks: int = 0  # BACK_UP, not SINK, after an empty sweep
    confirm_frames: int = 2  # of the last 4 frames
    descend_s: float = 4.0
    descend_N: float = 0.35
    backup_s: float = 4.0  # about 0.4 m at 0.1 m/s; time it in the tank
    backup_N: float = 0.35
    max_backups: int = 2
    back_out_s: float = 3.0
    # POINT, with the statue mission's heave bursts in degrees
    point_deg: float = 4.0  # opening within this of the heading and of level, on settle_frames frames
    settle_frames: int = 3
    heave_start_deg: float = 3.0  # under point_deg, so an opening that blocks the exit always starts a heave
    heave_stop_deg: float = 1.5
    max_rate_dps: float = 8.0
    max_yaw_torque_Nm: float = 0.024
    brake_torque_Nm: float = 0.026
    pulse_s: float = 0.08
    approach_N: float = 0.24
    range_N: float = 0.16  # forward or back to hold the stand-off
    # outline diameter over frame width: about 0.6-0.77 m at 53 deg of view. The hoop then spans 23-28 deg of
    # the 41 deg vertical view, which leaves room for about 9 deg of pitch before it clips (2026-12-09 tank
    # run: 0.60 left 4 deg, and pitching 13 deg lost the opening)
    standoff_size: tuple = (0.40, 0.50)
    # Camera angles are levelled with the roll and pitch at the frame's time: pitching 6 deg in a heave burst
    # moved the opening 6 deg in the image, which the old POINT heave chased (2026-12-09)
    level_sightings: bool = True
    # Height: gentle both ways, low in the tank (module docstring). The 2026-12-09 22:38 run, lift only with
    # --buoyancy -0.08, floated up toward the surface over the whole run while the camera showed the opening
    # 8-26 deg below; the 22:21 run's 0.25 N heave bursts overshot by 10-12 deg.
    height_down_N: float = 0.10
    height_up_N: float = 0.15
    height_kp_N_per_m: float = 1.5  # camera: on the opening's levelled height offset
    height_kd_N_per_m_s: float = 3.0
    height_ki_N_per_m_s: float = 0.05  # learns about 0.1 N in 10 s at 0.2 m off
    height_i_max_N: float = 0.15
    search_sink_N: float = 0.06  # searching with no sonar height: sink gently toward the floor
    sonar_kp_N_per_m: float = 1.0  # searching: on the down sonar height minus scan_height_m
    sonar_fresh_s: float = 3.0  # a sonar height this old still steers
    floor_guard_m: float = 0.12  # a sonar height under this allows no downward push
    # A frame whose hoop is over outlier_bearing_deg from the last outlier_window_s of sightings, or over
    # outlier_size_ratio bigger or smaller than the last one, is ignored unless outlier_confirm frames in a row agree with each
    # other. The retrained model marked patches of the blue wall as the opening at 1-1.9 frame widths, and
    # each one moved the heading goal by up to 23 deg (2026-12-09 22:21).
    outlier_bearing_deg: float = 12.0
    outlier_size_ratio: float = 1.5
    outlier_window_s: float = 1.0
    outlier_confirm: int = 3
    # Band-only frames close in (POINT near the stand-off, COMMIT): a crescent's centre lies 10-15 deg off the opening, so they do
    # not move the heading goal. No opening for this long backs out to see the whole hoop.
    opening_wait_s: float = 2.0
    # Close in, commit rather than back away (2026-12-09 21:57 run: the hoop at 63-99% of the frame, level,
    # and the vehicle backed out every time). A hoop at least commit_close_size with the opening within
    # commit_close_deg of the heading and of level, and within commit_close_y_m of the axis line when that is
    # known, commits from POINT; lost that close and level, it starts the blind pass.
    commit_close_size: float = 0.55
    commit_close_deg: float = 6.0
    commit_close_y_m: float = 0.03  # 2026-12-09 22:49: committing close without a line-up clipped the side
    # Backing off to the stand-off in POINT that does not shrink the hoop by blocked_shrink within
    # blocked_after_s means a wall is behind: the current distance becomes the stand-off and it stops
    # reversing (2026-12-09 23:41: 70 s of 0.20 N reverse against the back wall, the hoop at 66-71%)
    blocked_after_s: float = 5.0
    blocked_shrink: float = 0.92
    # A clipped opening still gives the height offset's direction: clipped at the top, the opening is at
    # least clipped_offset_m above; at the bottom, below
    clipped_offset_m: float = 0.02
    # POINT past this long commits at twice the ready tolerances
    point_patience_s: float = 20.0
    heading_deadband_deg: float = 0.5  # pure pursuit: 1.5 deg would be 10 mm at 0.4 m
    # Stand-off tolerances are measured at the hoop. COMMIT continues to track the opening as it closes in.
    aim_deg: float = 4.0
    lineup_rate_dps: float = 4.0
    # Sway in POINT, alongside the turn: PD on the distance off the axis line, gentle, while the heading is
    # within sway_heading_deg of the opening (body sway is then nearly square to the line of sight). Since
    # 2026-12-09 every thruster may run at once, so T6 sways while T1 and T2 turn; the old LINE_UP ran them in
    # turn and lined up rarely, and the vehicle kept clipping the side of the hoop.
    y_kp_N_per_m: float = 2.0
    y_kd_N_per_m_s: float = 3.0
    y_ready_m: float = 0.010
    y_deadband_m: float = 0.004
    point_sway_N: float = 0.08
    sway_heading_deg: float = 15.0
    offset_alpha: float = 0.4  # alpha-beta filter on the offsets, per frame
    offset_beta: float = 0.1
    max_offset_gap_s: float = 0.6
    axis_window_s: float = 2.0
    axis_min_samples: int = 5
    axis_agreement_deg: float = 12.0
    # Parallax size is trusted only when band surrounds the opening (hoop_target.py ring_coverage); with a
    # crescent it gives the side of the axis, capped to this, so the line-up moves toward the axis in steps
    min_ring_coverage: float = 0.75
    axis_max_parallax: float = 0.8
    launch_axis_margin_deg: float = 30.0
    no_commit: bool = False  # end the run once lined up (--hoop-no-commit), for tank tests of POINT
    # Search height from the down sonar, when it answers (sonar_height.py checks every reading)
    use_sonar: bool = True
    scan_height_m: float = 0.20  # vehicle centre above the floor while searching; the hoop's centre is at 0.15 m
    sonar_deadband_m: float = 0.03
    # A searching vehicle is not this high: the same run read a steady 0.81 m (0.90 m, the water depth) for
    # 15 s while the camera showed it below the hoop, and heaved down toward 0.20 m all that time.
    sonar_max_height_m: float = 0.75
    # The drift between two readings adjusts the trim, but each reading is off by a few centimetres and a
    # burst's motion lasts after it ends, so: small steps, readings well apart, and none soon after a burst.
    commit_N: float = 0.25  # gentler than the 0.35 N before 2026-12-09 22:45
    blind_size: float = 0.90
    blind_clipped_size: float = 0.70  # clipped, or lost, this close: it is filling the frame
    pass_speed_m_s: float = 0.085  # forward speed under commit_N, scaled from 0.10 m/s at 0.35 N; time it in the tank
    rear_clearance_m: float = 0.58  # 0.11 m band, 0.42 m hull and 0.05 m beyond the far rim


@dataclass
class HoopSighting:
    """One frame's hoop target, with the fields the statue mission's log and LOST phase read."""
    t: float
    bearing: float  # rad, + to starboard
    elevation: float  # rad, + below the image centre
    fill: float  # outline diameter over frame width
    clipped: tuple
    source: str
    parallax: object  # (x/R, y/R) or None
    angular_radius: float  # rad, half the outline's height
    track_id: int = 0
    label: str = "hoop"
    ring_coverage: object = None  # share of directions around the opening with band outside it, or None
    image_elevation: object = None  # rad, before levelling with roll and pitch

    @property
    def has_opening(self):
        return self.source in ("opening", "hole")

    @property
    def range_m(self):
        return HOOP_RADIUS_M / max(math.tan(self.angular_radius), 1e-3)


def parse_target(message, focal_px):
    """The hoop target in one camera message as a HoopSighting, or None."""
    target = message.get("hoop_target")
    if not isinstance(target, dict):
        return None
    try:
        width, height = message.get("frame", (1280, 960))
        focal = focal_px * width / 1280.0
        u, v = map(float, target["center_px"])
        half_height = float(target["outer_px"][3])
        parallax = target.get("parallax")
        parallax = None if parallax is None else tuple(map(float, parallax))
        coverage = target.get("ring_coverage")
        coverage = None if coverage is None else float(coverage)
        sighting = HoopSighting(
            t=float(message["t"]), bearing=math.atan2(u - width / 2, focal),
            elevation=math.atan2(v - height / 2, focal), fill=float(target["size"]),
            clipped=tuple(target.get("clipped", ())), source=str(target.get("source", "")), parallax=parallax,
            angular_radius=math.atan2(half_height, focal), ring_coverage=coverage)
    except (KeyError, ValueError, TypeError, IndexError):
        return None
    values = (sighting.bearing, sighting.elevation, sighting.fill, sighting.angular_radius) + (parallax or ())
    return sighting if all(map(math.isfinite, values)) else None


class HoopMission(StatueApproach):
    """The statue mission's startup, sweep and thrust controllers, steering on the 2D hoop target."""

    active_phases = (SCAN, LOST, DESCEND, POINT, COMMIT, BLIND, BACK_OUT, BACK_UP)
    approach_phases = (DESCEND, POINT, COMMIT, BLIND, BACK_OUT, BACK_UP)
    committed_phases = (BLIND,)
    sign_check_phases = ()  # the yaw sign is known (--yaw-sign -1): the check flipped it twice wrongly on 2026-12-09
    timeout_result = "hoop passage incomplete"

    def __init__(self, stabilizer, vision, plan=None):
        super().__init__(stabilizer, vision, plan or HoopPlan())
        p = self.plan
        self.seen = deque(maxlen=4)
        self.launch_yaw = self.axis_yaw = None
        self.axis_measured = False
        self.axis_samples = deque()  # (frame time, axis heading estimate)
        self.tilts = deque()  # (time, roll, pitch), for levelling camera angles at the frame's time
        self.opening_at = None  # control time of the last frame with the opening in it
        self.hold_override = None  # POINT to BLIND: the push (+ down) _horizontal pulses in place of the hold
        self.recent = deque()  # (frame time, hoop heading, fill) of accepted sightings
        self.outliers = []  # rejected sightings in a row, the same form
        self.counted_t = None
        self.settled = 0  # distinct frames meeting the current phase's exit test
        self.backups = 0
        self.sway_pulse = Pulser(p.min_push_N, p.pulse_s)
        self.sway_sent = 0.0
        self.sway_cmd = 0.0  # N, + starboard: POINT's sway for the next _horizontal step
        self.reverse_since = None  # (time, fill) when POINT started backing off to the stand-off
        self.standoff_high = None  # the stand-off's upper size once a wall blocks backing off, or None
        self.wide = False  # sweeping with final_sweep_deg
        self.trim_pulse = Pulser(3 * p.min_push_N, p.pulse_s)  # T3-T5
        self.offset_t = None
        self.z = self.y = None  # metres: opening below the camera axis; camera to starboard of the axis line
        self.z_rate = self.y_rate = 0.0
        self.blind_yaw = self.blind_until = None
        self.lined_up = False
        self.old_runner = False
        self.sonar = SonarHeight(SonarHeightConfig(max_height_m=p.sonar_max_height_m))
        self.sonar_reason = None  # what happened to the last down sonar report
        self.height_i = 0.0  # N, + down: the integral of the height error
        self.height_t = None  # time of the last integral update
        self.height_push = 0.0  # N, + down: the last vertical push sent for height
        self.floor_min = None  # (vertical distance, raw range, tilt deg, time, phase): the shortest down reading
        self.floor_min_printed = math.inf
        if p.use_sonar:
            stabilizer.sonar_listener = self._on_sonar

    # Startup -----------------------------------------------------------------------------

    def _finish_settling(self, now):
        super()._finish_settling(now)
        if self.mode != SCAN:
            return  # still settling
        self.launch_yaw = self.axis_yaw = self.stab.attitude.yaw
        if self.plan.descend_s > 0:
            self._enter(DESCEND, now, f"settled; descending {self.plan.descend_s:g} s toward the floor")

    def _scan_from_launch(self, now, reason, look_s=None):
        self._start_scan(now, self.launch_yaw, 1.0, self.plan.look_ahead_s if look_s is None else look_s, reason)

    # Vision ------------------------------------------------------------------------------

    def _on_frame(self, now, message):
        if "hoop_target" not in message:
            if not self.old_runner:
                self.old_runner = True
                print("WARNING: the camera runner sends no hoop_target: update raspberry_pi/imx500_seg.py "
                      "on the Pi", flush=True)
            return
        sighting = parse_target(message, self.plan.focal_px)
        self.seen.append(sighting is not None)
        if sighting is None:
            return
        sighting = self._level(sighting)
        if not self._plausible(sighting):
            return
        self.sighting = sighting
        # Close in, a band-only frame does not move the heading goal: a crescent's centre sits off the opening
        close = self.mode == COMMIT or (self.mode == POINT and self.opening_at is not None
                                        and now - self.opening_at <= self.plan.opening_wait_s)
        if sighting.has_opening:
            self.opening_at = now
        if sighting.has_opening or not close:
            self.goal_yaw = wrap_pi(self._yaw_at(sighting.t) + sighting.bearing)
        opening_visible = not sighting.clipped and sighting.has_opening
        if opening_visible and sighting.parallax is not None and self.mode in (POINT, COMMIT):
            self._add_axis_sample(sighting)
        if opening_visible or (self.mode == COMMIT and sighting.has_opening) or self.mode != POINT:
            self._update_offsets(sighting)
        elif sighting.has_opening:
            self._update_height_from_clipped(sighting)
        if self.mode in (SCAN, LOST, BACK_UP) and sum(self.seen) >= self.plan.confirm_frames:
            self._enter_point(now, f"hoop seen at {math.degrees(sighting.bearing):+.0f} deg: pointing at it")

    def _plausible(self, s):
        """False for a frame whose hoop jumps away from the last second's sightings in heading or size.

        A run of outlier_confirm rejected frames that agree with each other is taken as the hoop having
        really moved, and restarts the history from them.
        """
        plan = self.plan
        entry = (s.t, wrap_pi(self._yaw_at(s.t) + s.bearing), max(s.fill, 1e-3))
        while self.recent and s.t - self.recent[0][0] > plan.outlier_window_s:
            self.recent.popleft()

        def agrees(ref):
            ratio = entry[2] / ref[2]
            return (abs(wrap_pi(entry[1] - ref[1])) <= math.radians(plan.outlier_bearing_deg)
                    and 1 / plan.outlier_size_ratio <= ratio <= plan.outlier_size_ratio)

        if not self.recent:
            ok = True
        else:
            heading = math.atan2(sum(math.sin(r[1]) for r in self.recent), sum(math.cos(r[1]) for r in self.recent))
            ok = agrees((0.0, heading, self.recent[-1][2]))  # size against the last frame: it grows closing in
        if not ok:
            if self.outliers and not agrees(self.outliers[-1]):
                self.outliers = []
            self.outliers.append(entry)
            if len(self.outliers) < plan.outlier_confirm:
                return False
            self.recent = deque(self.outliers[:-1])
        self.outliers = []
        self.recent.append(entry)
        return True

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

    def _level(self, s):
        """The sighting with bearing and elevation measured from the level, not from the camera axis.

        The camera turns with the hull, so a pitch of 6 deg moves the opening 6 deg in the image. The ray to
        the opening is rotated by the roll, then the pitch at the frame's time (ZYX, body Z down).
        """
        if not self.plan.level_sightings:
            return s
        roll, pitch = self._tilt_at(s.t)
        x, y, z = 1.0, math.tan(s.bearing), math.tan(s.elevation)
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        y, z = cr * y - sr * z, sr * y + cr * z
        x, z = cp * x + sp * z, -sp * x + cp * z
        return replace(s, bearing=math.atan2(y, x), elevation=math.atan2(z, math.hypot(x, y)),
                       image_elevation=s.elevation)

    def _add_axis_sample(self, s):
        """One axis heading estimate from rim parallax: the line of sight plus asin(x / range)."""
        plan = self.plan
        px = s.parallax[0]
        if s.ring_coverage is not None and s.ring_coverage < plan.min_ring_coverage:
            px = float(np.clip(px, -plan.axis_max_parallax, plan.axis_max_parallax))  # a crescent: side only
        ratio = float(np.clip(px * math.tan(s.angular_radius), -0.9, 0.9))
        estimate = wrap_pi(self.goal_yaw + math.asin(ratio))
        self.axis_samples.append((s.t, estimate))
        while self.axis_samples and s.t - self.axis_samples[0][0] > plan.axis_window_s:
            self.axis_samples.popleft()
        if len(self.axis_samples) >= plan.axis_min_samples:
            angles = np.array([a for _, a in self.axis_samples])
            mean = math.atan2(np.sin(angles).mean(), np.cos(angles).mean())
            spread = max(abs(wrap_pi(angle - mean)) for angle in angles)
            if spread <= math.radians(plan.axis_agreement_deg):
                if not self.axis_measured or abs(wrap_pi(mean - self.axis_yaw)) > math.radians(plan.axis_agreement_deg):
                    self.y, self.y_rate = None, 0.0
                self.axis_yaw = mean
                self.axis_measured = True

    def _update_offsets(self, s):
        """Height and sideways offsets in metres and their rates, through an alpha-beta filter per axis.

        Mask edges move by several pixels from frame to frame, so the controller and the ready test use the
        filtered values. A gap over max_offset_gap_s, or the first frame, starts the filter again.
        """
        plan = self.plan
        z = s.range_m * math.tan(s.elevation)
        y = None
        if self.axis_yaw is not None and (self.axis_measured or
                abs(self.line_error()) <= math.radians(plan.launch_axis_margin_deg)):
            y = self.lateral_m()
        dt = None if self.offset_t is None else s.t - self.offset_t
        if dt is None or not 0 < dt <= plan.max_offset_gap_s:
            self.z, self.z_rate = z, 0.0
            self.y, self.y_rate = y, 0.0
        else:
            self.z, self.z_rate = self._alpha_beta(self.z, self.z_rate, z, dt)
            if y is None or self.y is None:
                self.y, self.y_rate = y, 0.0
            else:
                self.y, self.y_rate = self._alpha_beta(self.y, self.y_rate, y, dt)
        self.offset_t = s.t

    def _update_height_from_clipped(self, s):
        """The height offset from a clipped opening: its visible centre, pushed past level toward the clipped
        edge, since the hidden part lies beyond it. Clipped at both top and bottom says nothing."""
        plan = self.plan
        edges = set(s.clipped)
        if {"top", "bottom"} <= edges:
            return
        z = s.range_m * math.tan(s.elevation)
        if "top" in edges:
            z = min(z, -plan.clipped_offset_m)
        elif "bottom" in edges:
            z = max(z, plan.clipped_offset_m)
        dt = None if self.offset_t is None else s.t - self.offset_t
        if self.z is None or dt is None or not 0 < dt <= plan.max_offset_gap_s:
            self.z, self.z_rate = z, 0.0
        else:
            self.z, self.z_rate = self._alpha_beta(self.z, self.z_rate, z, dt)
        self.offset_t = s.t

    def _alpha_beta(self, value, rate, measured, dt):
        predicted = value + rate * dt
        residual = measured - predicted
        return predicted + self.plan.offset_alpha * residual, rate + self.plan.offset_beta * residual / dt

    def _fresh(self, now):
        s = self.sighting
        return s is not None and now - s.t <= self.plan.lost_s

    def _count(self, ok):
        """Distinct frames in a row for which ok held."""
        t = self.sighting.t
        if t != self.counted_t:
            self.counted_t = t
            self.settled = self.settled + 1 if ok else 0
        return self.settled

    def _enter_point(self, now, reason):
        self.settled, self.counted_t = 0, None
        self.reverse_since = self.standoff_high = None
        self.heaving_since = None
        self._enter(POINT, now, reason)

    # Down sonar --------------------------------------------------------------------------

    def _on_sonar(self, sensor, range_m, age_s):
        """Stabilizer.sonar_listener: every sonar report, once, just after it arrives."""
        if sensor != DOWN_SONAR:
            return
        now = self.stab.last_step or 0.0
        roll, pitch, _ = self.stab.attitude.euler
        tilt = max(abs(roll), abs(pitch))
        self.sonar_reason = self.sonar.add(now - age_s, range_m, tilt, now)
        self._note_floor(now, range_m, tilt)

    def _note_floor(self, now, range_m, tilt):
        """Keep the shortest down sonar distance of the run, to learn where the tank floor is."""
        if (range_m is None or not math.isfinite(range_m) or range_m <= 0 or self.mode not in self.active_phases
                or tilt > math.radians(15)):
            return
        vertical = range_m * math.cos(tilt)
        if self.floor_min is None or vertical < self.floor_min[0]:
            self.floor_min = (vertical, range_m, math.degrees(tilt), now, self.mode)
            if vertical <= self.floor_min_printed - 0.02:
                self.floor_min_printed = vertical
                print(f"down sonar: shortest so far {vertical:.3f} m to the floor (raw {range_m:.3f} m, "
                      f"tilt {math.degrees(tilt):.0f} deg, {self.mode})", flush=True)

    def _enter(self, mode, now, reason=""):
        super()._enter(mode, now, reason)
        if mode in (DONE, ABORT) and self.floor_min is not None:
            vertical, raw, tilt, t, phase = self.floor_min
            print(f"down sonar: shortest distance to the floor this run {vertical:.3f} m (raw {raw:.3f} m, "
                  f"tilt {tilt:.0f} deg, at {t:.1f} s in {phase})", flush=True)

    # Thruster set for sway ---------------------------------------------------------------

    def _horizontal(self, now, rate_ref, surge):
        """Turn and forward on T1 and T2, and POINT's sway on T6 (sway_cmd), with the push for height sent as
        heave pulses in between: a --max-active 3 run cannot run T1 and T2 with T3-T5, so a steady push mixed
        in with them would be cut. Every phase's turning steps come through here."""
        sway, self.sway_cmd = self.sway_cmd, 0.0
        self.sway_sent = 0.0
        hold = self._height_push(now) if self.hold_override is None else self.hold_override
        self.hold_override = None
        if hold:
            pulse = self.trim_pulse(now, hold)
            if pulse:
                extra = super()._vertical(now, 0.0)  # T3-T5 alone for this pulse
                self.heave_sent = pulse
                extra[2] = pulse
                return extra
        extra = super()._horizontal(now, rate_ref, surge)
        extra[2] = 0.0
        if sway:
            self.sway_sent = self.sway_pulse(now, sway)
            extra[1] = self.sway_sent
        else:
            self.sway_pulse.reset()
        return extra

    def _vertical(self, now, down_N):
        self.sway_sent = 0.0
        return super()._vertical(now, down_N)

    def _close_and_centred(self, s, error):
        """A close hoop with the opening near the heading, level, and near the axis line when that is known."""
        plan = self.plan
        limit = math.radians(plan.commit_close_deg)
        return (s.has_opening and s.fill >= plan.commit_close_size and abs(error) < limit
                and abs(s.elevation) < limit and (self.y is None or abs(self.y) < plan.commit_close_y_m))

    def _opening_lost(self, now):
        """True once POINT or COMMIT has gone opening_wait_s with no frame showing the opening."""
        since = self.mode_since if self.opening_at is None else max(self.opening_at, self.mode_since)
        return now - since > self.plan.opening_wait_s

    # Phases ------------------------------------------------------------------------------

    def _sweep_widths(self):
        return self.plan.final_sweep_deg if self.wide else self.plan.sweep_deg

    def _scan(self, now, yaw):
        sweeps = self.sweeps_done
        extra = super()._scan(now, yaw)
        if self.sweeps_done > sweeps:
            if self.backups < self.plan.max_backups:
                self.backups += 1
                self._enter(BACK_UP, now, f"sweep found no hoop: backing up {self.plan.backup_s:g} s to see more "
                                          f"(back-up {self.backups} of {self.plan.max_backups})")
                return self._horizontal(now, 0.0, 0.0)
            if not self.wide:
                self.wide = True
                self.reason = "no hoop after the back-ups: sweeping wider in place"
        return extra

    def _approach(self, now, yaw):
        plan = self.plan
        elapsed = now - self.mode_since
        if self.mode == DESCEND:
            floor = self.sonar.height(now)
            low_enough = (floor is not None and floor[0] > self.mode_since
                          and floor[1] <= plan.scan_height_m + plan.sonar_deadband_m)
            if elapsed < plan.descend_s and not low_enough:
                return self._vertical(now, plan.descend_N)
            if low_enough:
                self.reason = f"the down sonar shows {floor[1]:.2f} m above the floor: descent done"
            if self._fresh(now) and sum(self.seen) >= plan.confirm_frames:
                self._enter_point(now, "descended with the hoop in view: pointing at it")
            else:
                self._scan_from_launch(now, "descended; looking ahead, then sweeping")
            return self._horizontal(now, 0.0, 0.0)
        if self.mode == BACK_UP:
            if elapsed >= plan.backup_s:
                self._scan_from_launch(now, f"backed up; sweeping again (set {self.sweeps_done + 1})", 0.0)
                return self._horizontal(now, 0.0, 0.0)
            return self._horizontal(now, self._heading_rate(self.launch_yaw), -plan.backup_N)
        if self.mode == BLIND:
            if now >= self.blind_until:
                self._enter(DONE, now, "through the hoop: blind pass finished on the timer")
                return np.zeros(6)
            return self._horizontal(now, self._heading_rate(self.blind_yaw), plan.commit_N)
        s = self.sighting
        if self.mode == BACK_OUT:
            if (self._fresh(now) and s.t > self.mode_since and s.fill <= self._standoff()[1]
                    and s.has_opening and not s.clipped):
                self._enter_point(now, "hoop back in view: pointing at it")
            elif elapsed >= plan.back_out_s:
                self._enter(LOST, now, "hoop still not in view after backing out: holding heading")
                return self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)
            else:
                return self._horizontal(now, self._heading_rate(self.goal_yaw), -plan.backup_N)
        if not self._fresh(now):
            return self._lost(now)
        if self.mode == POINT:
            return self._point(now, yaw, s)
        return self._commit(now, yaw, s)

    def _lost(self, now):
        s, plan = self.sighting, self.plan
        self.heaving_since = None
        hold = self._heading_rate(self.goal_yaw)
        if self.mode == COMMIT and s is not None and s.fill >= plan.blind_clipped_size:
            return self._start_blind(now, "hoop filled the frame and the network lost it: blind pass")
        if (self.mode in (POINT, COMMIT) and s is not None and s.has_opening
                and s.fill >= plan.commit_close_size and abs(s.elevation) < math.radians(plan.commit_close_deg)
                and (self.y is None or abs(self.y) < plan.commit_close_y_m)):
            return self._start_blind(now, f"hoop lost at {s.fill:.0%} of the frame, level with the opening: "
                                          f"blind pass on its heading")
        if (s is not None and s.fill >= plan.standoff_size[1] and self.mode in (POINT, COMMIT)
                and self.standoff_high is None):  # not back into the wall that blocked backing off
            self._enter(BACK_OUT, now, "hoop lost while close: backing out to see all of it")
            return self._horizontal(now, hold, -plan.backup_N)
        self._enter(LOST, now, "hoop out of view: holding heading")
        return self._horizontal(now, hold, 0.0)

    def _standoff(self):
        low, high = self.plan.standoff_size
        return low, high if self.standoff_high is None else max(high, self.standoff_high)

    def _range_surge(self, size, pointing, toward_N):
        low, high = self._standoff()
        if size > high:
            return -self.plan.range_N
        if size < low and pointing:
            return toward_N
        return 0.0

    def _point(self, now, yaw, s):
        """Turn to the opening, hold the stand-off and sway toward the axis line, all at once."""
        plan = self.plan
        error = wrap_pi(self.goal_yaw - yaw)
        if not s.has_opening or s.clipped:
            # No whole opening: turn only. Close and centred still commits; close and no opening backs out.
            if self._close_and_centred(s, error):
                if self._count(True) >= plan.settle_frames:
                    return self._commit_now(now, f"close ({s.fill:.0%} of the frame) and centred on the opening")
                return self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)
            if s.fill >= plan.standoff_size[0] and self._opening_lost(now):
                self._enter(BACK_OUT, now, f"no opening for {plan.opening_wait_s:g} s: backing out to see all of it")
                return self._horizontal(now, self._heading_rate(self.goal_yaw), -plan.backup_N)
            self._count(False)
            return self._horizontal(now, self._heading_rate(self.goal_yaw), self._hold_range(now, s, False, 0.0))
        steady = not self.braking and abs(self.rate) < math.radians(plan.surge_max_rate_dps)
        surge = self._hold_range(now, s, abs(error) < math.radians(plan.align_deg) and steady,
                                 plan.approach_N * min(1.0, 2.0 - 2.0 * abs(error) / math.radians(plan.align_deg)))
        if self.y is not None and abs(error) < math.radians(plan.sway_heading_deg) and abs(self.y) > plan.y_deadband_m:
            sway = -(plan.y_kp_N_per_m * self.y + plan.y_kd_N_per_m_s * self.y_rate)  # toward the axis line
            self.sway_cmd = float(np.clip(sway, -plan.point_sway_N, plan.point_sway_N))
        pointing = (abs(error) < math.radians(plan.aim_deg) and not self.braking
                    and abs(self.rate) < math.radians(plan.lineup_rate_dps)
                    and abs(s.elevation) < math.radians(plan.point_deg))
        at_standoff = self._standoff()[0] * 0.8 <= s.fill <= self._standoff()[1] * 1.2
        if now - self.mode_since > plan.point_patience_s:
            on_axis = self.y is None or abs(self.y) < 2 * plan.y_ready_m
        else:
            on_axis = self.y is not None and abs(self.y) < plan.y_ready_m
        close = self._close_and_centred(s, error)
        if self._count(close or (pointing and at_standoff and on_axis)) >= plan.settle_frames:
            self.lined_up = not close
            if plan.no_commit and not close:
                self._enter(DONE, now, "lined up with the hoop axis at the stand-off; --hoop-no-commit stops here")
                return np.zeros(6)
            offset = "" if self.y is None else f" ({self.y * 1000:+.0f} mm off the axis line)"
            return self._commit_now(now, (f"close ({s.fill:.0%} of the frame) and centred on the opening" if close
                                          else "pointed, level and on the axis line at the stand-off") + offset)
        return self._horizontal(now, self._heading_rate(self.goal_yaw), surge)

    def _hold_range(self, now, s, pointing, toward_N):
        """POINT's forward or reverse push for the stand-off. Reversing for blocked_after_s without the hoop
        shrinking means a wall is behind: the current size becomes the stand-off and it stops reversing."""
        plan = self.plan
        surge = self._range_surge(s.fill, pointing, toward_N)
        if surge >= 0:
            self.reverse_since = None
            return surge
        if self.reverse_since is None:
            self.reverse_since = (now, s.fill)
        elif now - self.reverse_since[0] > plan.blocked_after_s and s.fill > self.reverse_since[1] * plan.blocked_shrink:
            self.standoff_high = s.fill * 1.05
            self.reverse_since = None
            print(f"POINT: backing off for {plan.blocked_after_s:g} s left the hoop at {s.fill:.0%} of the frame: "
                  f"a wall behind; holding this distance as the stand-off", flush=True)
            return 0.0
        return surge

    def _commit_now(self, now, reason):
        self.settled, self.counted_t = 0, None
        self.sway_cmd = 0.0
        self._enter(COMMIT, now, reason + ": going through")
        return self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)

    def _height_push(self, now):
        """The vertical push for height, + down (module docstring)."""
        plan = self.plan
        if self.mode in (COMMIT, BLIND):
            # Never up while going through. Closing in, the opening drifts above the image centre and the camera
            # correction lifted 0.10-0.12 N, which BLIND then kept for 12 s: the vehicle rose 0.10 m through the
            # hoop (2026-12-09 23:23). Only the learned hold, and only when it pushes down; nothing is learned.
            self.height_t = now
            self.height_push = max(0.0, plan.buoyancy_N + self.height_i)
            return self.height_push
        floor = self.sonar.height(now)
        floor = None if floor is None or now - floor[0] > plan.sonar_fresh_s else floor[1]
        error = None
        if self.mode == POINT:
            if self.z is not None and self._fresh(now):
                error = self.z  # + the opening below: too high
                pd = plan.height_kp_N_per_m * self.z + plan.height_kd_N_per_m_s * self.z_rate
            else:
                pd = 0.0
        elif floor is not None:
            error = floor - plan.scan_height_m
            pd = plan.sonar_kp_N_per_m * error
        else:
            pd = plan.search_sink_N
        dt = 0.0 if self.height_t is None else min(0.1, max(0.0, now - self.height_t))
        self.height_t = now
        if error is not None:
            self.height_i = float(np.clip(self.height_i + plan.height_ki_N_per_m_s * error * dt,
                                          -plan.height_i_max_N, plan.height_i_max_N))
        # The learned hold goes out in full; only the correction on top of it is kept gentle
        push = plan.buoyancy_N + self.height_i + float(np.clip(pd, -plan.height_up_N, plan.height_down_N))
        if floor is not None and floor < plan.floor_guard_m:
            push = min(push, 0.0)
        self.height_push = push
        return push

    def line_error(self):
        """Line of sight minus axis heading, rad: + when the vehicle sits to port of the axis line."""
        return wrap_pi(self.goal_yaw - self.axis_yaw)

    def lateral_m(self):
        """Camera distance to starboard of the axis line, from the axis heading and the range."""
        return -self.sighting.range_m * math.sin(self.line_error())

    def _commit(self, now, yaw, s):
        plan = self.plan
        if s.fill >= plan.blind_size or (s.clipped and s.fill >= plan.blind_clipped_size):
            return self._start_blind(now, f"hoop fills {s.fill:.0%} of the frame: blind pass")
        if not s.has_opening and self._opening_lost(now):
            if s.fill >= plan.commit_close_size:
                return self._start_blind(now, f"hoop at {s.fill:.0%} of the frame with no opening in view: blind pass")
            self._enter(BACK_OUT, now, f"no opening for {plan.opening_wait_s:g} s: backing out to see all of it")
            return self._horizontal(now, self._heading_rate(self.goal_yaw), -plan.backup_N)
        error = wrap_pi(self.goal_yaw - yaw)
        surge = plan.commit_N * min(1.0, max(0.0, 2.0 - 2.0 * abs(error) / math.radians(plan.align_deg)))
        return self._horizontal(now, self._heading_rate(self.goal_yaw), surge)

    def _start_blind(self, now, reason):
        s, plan = self.sighting, self.plan
        self.blind_yaw = self.goal_yaw
        self.blind_until = now + (s.range_m + plan.rear_clearance_m) / plan.pass_speed_m_s
        self.heaving_since = None
        self._enter(BLIND, now, reason + f" for {self.blind_until - now:.1f} s")
        return self._horizontal(now, self._heading_rate(self.blind_yaw), plan.commit_N)

    # Log and video -----------------------------------------------------------------------

    def phase_text(self):
        if self.mode not in self.approach_phases:
            return super().phase_text()
        text = self.mode
        if self.sway_sent:
            text += " sway " + ("starboard" if self.sway_sent > 0 else "port")
        elif self.heave_sent:
            text += " heave " + ("down" if self.heave_sent > 0 else "up")
        elif self.surge_sent:
            text += " forward" if self.surge_sent > 0 else " back"
        if self.mode == POINT and self.axis_yaw is not None and self.goal_yaw is not None:
            text += f" | off axis {math.degrees(self.line_error()):+.1f} deg"
        if self.paused:
            text += f" | paused: {self.paused}"
        return text

    def log_fields(self):
        fields = super().log_fields()
        fields["hoop_phase"] = fields.pop("statue_phase")
        fields.pop("statue_seen")
        s = self.sighting
        deg = lambda v: None if v is None else round(math.degrees(v), 2)
        seen = None if s is None else dict(
            t=s.t, bearing_deg=deg(s.bearing), elevation_deg=deg(s.elevation),
            image_elevation_deg=deg(s.image_elevation), ring_coverage=s.ring_coverage, size=round(s.fill, 3),
            range_m=round(s.range_m, 3), source=s.source, clipped=list(s.clipped),
            parallax=None if s.parallax is None else [round(v, 3) for v in s.parallax])
        line = None if self.axis_yaw is None or self.goal_yaw is None else self.line_error()
        return dict(fields, hoop_seen=seen, launch_yaw_deg=deg(self.launch_yaw), axis_yaw_deg=deg(self.axis_yaw),
                    axis_samples=len(self.axis_samples), line_error_deg=deg(line),
                    lateral_m=None if self.y is None else round(self.y, 4),
                    height_off_m=None if self.z is None else round(self.z, 4),
                    sway_sent_N=round(self.sway_sent, 3), backups=self.backups, lined_up=self.lined_up,
                    floor_height_m=None if self.sonar.height(self.stab.last_step or 0.0) is None
                    else round(self.sonar.height(self.stab.last_step or 0.0)[1], 3),
                    floor_sonar=self.sonar_reason, floor_sonar_counts=dict(self.sonar.counts),
                    height_push_N=round(self.height_push, 4), height_i_N=round(self.height_i, 4),
                    down_sonar_min_m=None if self.floor_min is None else round(self.floor_min[0], 3),
                    blind_left_s=None if self.blind_until is None or self.mode != BLIND
                    else round(self.blind_until - (self.stab.last_step or 0.0), 2))
