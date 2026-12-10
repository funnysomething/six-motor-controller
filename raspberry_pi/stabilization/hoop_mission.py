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
    POINT     turn to the opening; close in to the stand-off size, or back off when nearer.
    LINE_UP   at the stand-off, in millimetres: a PD loop on the distance off the axis line (sway on T6),
              in bursts, while the turn keeps the opening centred. It also learns the push that holds
              height (the trim).
    COMMIT    forward on T1 and T2, turning to keep the opening centred (pure pursuit).
    BLIND     the hoop fills the frame: forward on the last heading for a time from the last range,
              then DONE. Camera gaps and the time limit do not stop it.

From POINT on the mission never pushes down. The hoop stands on the floor and the vehicle sinks slowly by
itself, so height is lift only (_lift): the push that holds height plus a PD term on the opening's height
off level, clipped to between nothing and point_lift_N up, sent as heave pulses between the turning and
forward pushes. Too high, it eases off and the vehicle sinks; below the opening's centre, it lifts gently.
BLIND keeps the lift COMMIT last sent.
    BACK_OUT  the hoop was lost while close but before it filled the frame: reverse until it is back.
    LOST      lost from further away: hold the heading, then sweep around where it was.

The hoop axis heading starts as the heading at the end of the still period, since the vehicle is put in
the water roughly facing the hoop. An unclipped opening with rim parallax gives its own estimate: a camera
x to starboard of the axis line sees the hoop at asin(x / range) to port of the axis. Several mutually
consistent estimates replace the launch heading. Without that agreement, the launch heading is only
used for sideways corrections when it is close to the current line of sight.

The down sonar, when it gives a reading that passes sonar_height.py's checks, holds the search height:
in DESCEND, SCAN and BACK_UP an accepted reading more than sonar_deadband_m off scan_height_m starts a heave
burst toward it, and the height change between two readings with no burst between them adjusts the trim.
DESCEND also stops early once the sonar shows the vehicle at the search height. With no accepted readings
none of this runs, and the mission behaves as if it had no sonar. From POINT on, only the camera steers.

Turning and forward use T1 and T2, heave T3-T5, and sway T6 with T3 and T4 holding roll. Only one of the
three runs at a time, so the run keeps to 3 thrusters at once. The height trim, plus --buoyancy, goes out as
short heave pulses between the turning and forward pushes in every phase.
"""

from collections import deque
from dataclasses import dataclass, replace
import math

import numpy as np

from .control import Target
from .mathutil import wrap_pi
from .sonar_height import SonarHeight, SonarHeightConfig
from .statue_approach import LOST, SCAN, ApproachPlan, Pulser, StatueApproach
from .supervisor import DONE

DESCEND, POINT, LINE_UP, COMMIT, BLIND, BACK_OUT, BACK_UP = (
    "DESCEND", "POINT", "LINE_UP", "COMMIT", "BLIND", "BACK_OUT", "BACK_UP")
HOOP_RADIUS_M = 0.1524
DOWN_SONAR = 2  # sonar role index: front, left, down
SWAY_THRUSTERS = (2, 3, 5)  # T3 and T4 hold roll while T6 pushes sideways, 65 mm below the centre of gravity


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
    # POINT height: lift only, sent as heave pulses between the turning steps, so the turn never stops. The
    # vehicle sinks slowly by itself: too high, the lift eases off and it sinks; too low, it lifts gently.
    # Heave bursts of 0.25 N each way overshot by 10-12 deg, and with T1 and T2 off in a burst the heading
    # coasted 10-25 deg past the opening; POINT took 33 s (2026-12-09 22:21).
    point_lift_N: float = 0.15  # most lift, including the --buoyancy hold
    point_kp_N_per_m: float = 1.5
    point_kd_N_per_m_s: float = 3.0
    # A frame whose hoop is over outlier_bearing_deg from the last outlier_window_s of sightings, or over
    # outlier_size_ratio bigger or smaller than the last one, is ignored unless outlier_confirm frames in a row agree with each
    # other. The retrained model marked patches of the blue wall as the opening at 1-1.9 frame widths, and
    # each one moved the heading goal by up to 23 deg (2026-12-09 22:21).
    outlier_bearing_deg: float = 12.0
    outlier_size_ratio: float = 1.5
    outlier_window_s: float = 1.0
    outlier_confirm: int = 3
    # Band-only frames in LINE_UP and COMMIT: a crescent's centre lies 10-15 deg off the opening, so they do
    # not move the heading goal. No opening for this long backs out to see the whole hoop.
    opening_wait_s: float = 2.0
    # Close in, commit rather than back away (2026-12-09 21:57 run: the hoop at 63-99% of the frame, level,
    # and the vehicle backed out every time). A hoop at least commit_close_size with the opening within
    # commit_close_deg of the heading and of level commits from POINT or LINE_UP; lost that close and level,
    # it starts the blind pass.
    commit_close_size: float = 0.55
    commit_close_deg: float = 6.0
    # LINE_UP past this long commits at twice the ready tolerances, without waiting for the height trim
    lineup_patience_s: float = 15.0
    heading_deadband_deg: float = 0.5  # pure pursuit: 1.5 deg would be 10 mm at 0.4 m
    # Stand-off tolerances are measured at the hoop. COMMIT continues to track the opening as it closes in.
    aim_deg: float = 4.0
    lineup_rate_dps: float = 4.0
    z_ready_m: float = 0.008
    # A vehicle that sinks or floats drifts off the hoop's height during the blind pass, when T1 and T2 push
    # and heave cannot run with them: with the model's 4 N per m/s of vertical drag, every 0.001 N of error
    # drifts it 2.5 mm in 10 s. So the trim, the push that holds height, goes out as short heave pulses
    # between the other pushes, as the statue mission's lift bursts do while it sweeps. It comes from the
    # vertical equation of motion averaged over the last trim_window_s of LINE_UP:
    #     trim = mean push applied + drag * height change / time + mass * climb-rate change / time
    # with the push the stabilizer actually applied (level control included). Height and climb rate at each
    # end come from a straight line fitted to the heights measured over trim_end_s there, so mask noise
    # mostly averages out; the trim used is the mean of the estimates over trim_stable_s.
    trim_window_s: float = 12.0
    trim_end_s: float = 2.0
    trim_max_N: float = 0.25
    trim_stable_N: float = 0.006  # commit once the estimates of the last trim_stable_s agree to this
    trim_stable_s: float = 3.0
    trim_wait_s: float = 18.0  # in LINE_UP: past this, accept estimates that agree to twice trim_stable_N
    y_kp_N_per_m: float = 4.0  # sway: PD on the distance off the axis line
    y_kd_N_per_m_s: float = 3.0
    y_ready_m: float = 0.010
    y_start_m: float = 0.010
    y_stop_m: float = 0.004
    sway_N: float = 0.16
    settle_m_s: float = 0.005  # a burst ends only once the offset has also stopped moving
    burst_max_s: float = 1.5  # then the next axis gets its turn
    turn_s: float = 1.0  # the turn's share after a burst that ran its full length
    burst_heading_deg: float = 6.0  # a burst stops when the heading drifts this far off the opening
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
    no_commit: bool = False  # end the run once lined up (--hoop-no-commit), for tank tests of the line-up
    # Search height from the down sonar, when it answers (sonar_height.py checks every reading)
    use_sonar: bool = True
    scan_height_m: float = 0.20  # vehicle centre above the floor while searching; the hoop's centre is at 0.15 m
    sonar_deadband_m: float = 0.03
    sonar_heave_N: float = 0.25
    sonar_heave_speed_m_s: float = 0.05  # assumed vertical speed under sonar_heave_N: sets the burst length
    sonar_burst_share: float = 0.5  # each burst covers this share of the error: the vehicle coasts on after it,
    # and the next reading, seconds later, finishes the job
    sonar_burst_min_s: float = 0.4
    sonar_burst_max_s: float = 1.5  # T1 and T2 are off in a burst: the sweep drifts back 4-13 deg in 2.5 s
    # After a burst the sweep turns for at least this long before the next one. On 2026-12-09 21:57 a burst
    # every 3-5 s undid each leg's progress, so the sweep kept starting its starboard leg again.
    sonar_burst_gap_s: float = 6.0
    # A searching vehicle is not this high: the same run read a steady 0.81 m (0.90 m, the water depth) for
    # 15 s while the camera showed it below the hoop, and heaved down toward 0.20 m all that time.
    sonar_max_height_m: float = 0.75
    # The drift between two readings adjusts the trim, but each reading is off by a few centimetres and a
    # burst's motion lasts after it ends, so: small steps, readings well apart, and none soon after a burst.
    sonar_trim_gain: float = 0.3  # share of drag x measured drift rate added to the trim per pair of readings
    sonar_trim_step_N: float = 0.01  # at most this much per pair
    sonar_drift_min_s: float = 3.0  # readings closer together than this say too little about the drift
    sonar_drift_max_s: float = 15.0
    sonar_settle_s: float = 2.0  # after a burst ends, before a reading counts toward the drift
    # COMMIT and BLIND
    commit_N: float = 0.35
    blind_size: float = 0.90
    blind_clipped_size: float = 0.70  # clipped, or lost, this close: it is filling the frame
    pass_speed_m_s: float = 0.10  # forward speed under commit_N; time it in the tank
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

    active_phases = (SCAN, LOST, DESCEND, POINT, LINE_UP, COMMIT, BLIND, BACK_OUT, BACK_UP)
    approach_phases = (DESCEND, POINT, LINE_UP, COMMIT, BLIND, BACK_OUT, BACK_UP)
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
        self.blind_hold = None  # the lift COMMIT last sent, kept through BLIND
        self.recent = deque()  # (frame time, hoop heading, fill) of accepted sightings
        self.outliers = []  # rejected sightings in a row, the same form
        self.counted_t = None
        self.settled = 0  # distinct frames meeting the current phase's exit test
        self.backups = 0
        self.sway_pulse = Pulser(p.min_push_N, p.pulse_s)
        self.sway_sent = 0.0
        self.burst_axis, self.burst_since = None, 0.0
        self.turn_due = False
        self.wide = False  # sweeping with final_sweep_deg
        self.trim_N = 0.0  # learned steady push to hold height, + down
        self.force_log = deque()  # (time, downward body force applied) at each LINE_UP step
        self.height_log = deque()  # (frame time, height offset as measured) in LINE_UP
        self.trim_log = deque()  # (time, trim estimate)
        self.trim_pulse = Pulser(3 * p.min_push_N, p.pulse_s)  # T3-T5
        self.offset_t = None
        self.z = self.y = None  # metres: opening below the camera axis; camera to starboard of the axis line
        self.z_rate = self.y_rate = 0.0
        self.blind_yaw = self.blind_until = None
        self.lined_up = False
        self.old_runner = False
        self.sonar = SonarHeight(SonarHeightConfig(max_height_m=p.sonar_max_height_m))
        self.sonar_reason = None  # what happened to the last down sonar report
        self.sonar_prev = None  # (measured_at, height, bursts so far) of the last reading used in the search
        self.sonar_bursts = 0
        self.sonar_burst_until = 0.0
        self.sonar_burst_force = 0.0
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
        close = self.mode in (LINE_UP, COMMIT)
        if sighting.has_opening:
            self.opening_at = now
        if sighting.has_opening or not close:
            self.goal_yaw = wrap_pi(self._yaw_at(sighting.t) + sighting.bearing)
        opening_visible = not sighting.clipped and sighting.has_opening
        if opening_visible and sighting.parallax is not None and self.mode in (POINT, LINE_UP, COMMIT):
            self._add_axis_sample(sighting)
        if opening_visible or (self.mode == COMMIT and sighting.has_opening) or not close:
            self._update_offsets(sighting)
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
        if self.mode == LINE_UP:  # frozen from COMMIT on: the closing range disturbs the height reading
            self.height_log.append((s.t, z))
            self._estimate_trim(s.t)

    def step(self, now, health):
        percents = super().step(now, health)
        if self.mode == LINE_UP and self.controlling:
            self.force_log.append((now, float(self.stab.B[2] @ self.stab.applied_forces)))  # body Z: + down
        return percents

    def _estimate_trim(self, now):
        """The push that holds height, from the vertical equation of motion over the last trim_window_s.

        The vehicle is h above the hoop's centre, h = the opening's offset below the camera axis. With u the
        push down and d the steady downward force (sinking), m dh'/dt = -u - d - b h', so over the window
        d = -mean(u) - b (h1 - h0) / T - m (h1' - h0') / T, and the push that holds height is -d.
        """
        plan = self.plan
        for log in (self.force_log, self.height_log):
            while log and now - log[0][0] > plan.trim_window_s:
                log.popleft()
        forces, heights = self.force_log, self.height_log
        if len(forces) < 2 or forces[-1][0] - forces[0][0] < 0.9 * plan.trim_window_s:
            return
        times = np.array([t for t, _ in forces])
        t_start, t_end = times[0], times[-1]
        ends = []
        for picked in ([h for h in heights if h[0] - t_start <= plan.trim_end_s],
                       [h for h in heights if t_end - h[0] <= plan.trim_end_s]):
            if len(picked) < 6:
                return  # too many frames missed at this end
            t, h = np.array(picked).T
            if t[-1] - t[0] < 0.5 * plan.trim_end_s:
                return
            slope, intercept = np.polyfit(t - t.mean(), h, 1)
            ends.append((t.mean(), intercept, slope))  # time, height and climb rate at the segment's middle
        (t0, h0, v0), (t1, h1, v1) = ends
        inside = (times >= t0) & (times <= t1)  # the push over the same span as the height change
        if inside.sum() < 2:
            return
        span = times[inside][-1] - times[inside][0]
        pushes = np.array([f for _, f in forces])[inside]
        mean_push = float(np.sum(pushes[:-1] * np.diff(times[inside])) / max(span, 1e-3))
        hydro = self.stab.params["hydro"]
        trim = (mean_push + hydro["drag_lin"][2] * (h1 - h0) / max(t1 - t0, 1e-3)
                + hydro["m_eff"][2] * (v1 - v0) / max(t1 - t0, 1e-3)) - plan.buoyancy_N
        self.trim_log.append((now, float(np.clip(trim, -plan.trim_max_N, plan.trim_max_N))))
        while self.trim_log and now - self.trim_log[0][0] > plan.trim_stable_s:
            self.trim_log.popleft()
        self.trim_N = float(np.mean([v for _, v in self.trim_log]))

    def trim_ready(self, slack=1.0):
        """Estimates span trim_stable_s and agree to slack times trim_stable_N."""
        log, plan = self.trim_log, self.plan
        if not log or log[-1][0] - log[0][0] < 0.9 * plan.trim_stable_s:
            return False
        values = [v for _, v in log]
        return max(values) - min(values) <= slack * plan.trim_stable_N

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
        self.heaving_since = None
        self._enter(POINT, now, reason)

    # Down sonar --------------------------------------------------------------------------

    def _on_sonar(self, sensor, range_m, age_s):
        """Stabilizer.sonar_listener: every sonar report, once, just after it arrives."""
        if sensor != DOWN_SONAR:
            return
        now = self.stab.last_step or 0.0
        roll, pitch, _ = self.stab.attitude.euler
        self.sonar_reason = self.sonar.add(now - age_s, range_m, max(abs(roll), abs(pitch)), now)
        if self.sonar_reason == "accepted" and self.mode in (SCAN, BACK_UP):
            self._sonar_correct(now, *self.sonar.height(now))

    def _sonar_correct(self, now, measured_at, height):
        """One accepted height while searching: adjust the trim from the drift, and heave back if far off."""
        plan = self.plan
        prev = self.sonar_prev
        settled = self.sonar_burst_until + plan.sonar_settle_s
        if prev is not None and prev[0] >= settled and measured_at >= settled:
            if measured_at - prev[0] < plan.sonar_drift_min_s:
                return self._sonar_heave(now, height)  # keep the earlier reading as the start of the drift
            if measured_at - prev[0] <= plan.sonar_drift_max_s:
                rate = (height - prev[1]) / (measured_at - prev[0])  # + rising: push down more
                drag = self.stab.params["hydro"]["drag_lin"][2]
                step = float(np.clip(plan.sonar_trim_gain * drag * rate, -plan.sonar_trim_step_N,
                                     plan.sonar_trim_step_N))
                self.trim_N = float(np.clip(self.trim_N + step, -plan.trim_max_N, plan.trim_max_N))
        self.sonar_prev = (measured_at, height, self.sonar_bursts)
        self._sonar_heave(now, height)

    def _sonar_heave(self, now, height):
        plan = self.plan
        error = height - plan.scan_height_m  # + too high: push down
        if abs(error) > plan.sonar_deadband_m and now >= self.sonar_burst_until + (
                plan.sonar_burst_gap_s if self.sonar_bursts else 0.0):
            self.sonar_burst_force = math.copysign(plan.sonar_heave_N, error)
            self.sonar_burst_until = now + float(np.clip(plan.sonar_burst_share * abs(error) / plan.sonar_heave_speed_m_s,
                                                         plan.sonar_burst_min_s, plan.sonar_burst_max_s))
            self.sonar_bursts += 1
            self.heave_pulse.reset()

    # Thruster set for sway ---------------------------------------------------------------

    def _lateral(self, now, sway_N):
        """Sway on T6 with T3 and T4 holding roll; T1, T2 and T5 off, so the vehicle coasts in yaw."""
        stab = self.stab
        stab.healthy[:] = False
        stab.healthy[list(SWAY_THRUSTERS)] = True
        stab.control_yaw = False
        stab.target = Target(yaw=stab.attitude.yaw, hold_yaw=False)
        self.yaw_integral = 0.0
        self.rate_ref = self.yaw_torque = 0.0
        self.last_control = now
        self.surge, self.heave = 0.0, 0.0
        self.yaw_sent = self.surge_sent = self.heave_sent = 0.0
        self.sign_history.clear()
        self.sway_sent = self.sway_pulse(now, sway_N)
        return np.array([0.0, self.sway_sent, self.plan.buoyancy_N + self.trim_N, 0, 0, 0])

    def _horizontal(self, now, rate_ref, surge):
        """Turn and forward on T1 and T2, with the push that holds height (--buoyancy plus the learned trim)
        sent as heave pulses in between: T1 and T2 cannot run with T3-T5 under the 3-thruster limit, so a
        steady push mixed in with them would be cut. Every phase's turning steps come through here."""
        self.sway_sent = 0.0
        hold = self.plan.buoyancy_N + self.trim_N if self.hold_override is None else self.hold_override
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
        return extra

    def _vertical(self, now, down_N):
        self.sway_sent = 0.0
        return super()._vertical(now, down_N)

    def _close_and_centred(self, s, error):
        """A close hoop with the opening near the heading and level: close enough to commit without a line-up."""
        plan = self.plan
        limit = math.radians(plan.commit_close_deg)
        return (s.has_opening and s.fill >= plan.commit_close_size and abs(error) < limit
                and abs(s.elevation) < limit)

    def _opening_lost(self, now):
        """True once LINE_UP or COMMIT has gone opening_wait_s with no frame showing the opening."""
        since = self.mode_since if self.opening_at is None else max(self.opening_at, self.mode_since)
        return now - since > self.plan.opening_wait_s

    # Phases ------------------------------------------------------------------------------

    def _sweep_widths(self):
        return self.plan.final_sweep_deg if self.wide else self.plan.sweep_deg

    def _scan(self, now, yaw):
        if now < self.sonar_burst_until:  # the sweep's turn coasts meanwhile, as for the statue's lift bursts
            return self._vertical(now, self.sonar_burst_force + self.trim_N)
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
            if now < self.sonar_burst_until:
                return self._vertical(now, self.sonar_burst_force + self.trim_N)
            if elapsed >= plan.backup_s:
                self._scan_from_launch(now, f"backed up; sweeping again (set {self.sweeps_done + 1})", 0.0)
                return self._horizontal(now, 0.0, 0.0)
            return self._horizontal(now, self._heading_rate(self.launch_yaw), -plan.backup_N)
        self.hold_override = None
        if self.mode in (POINT, LINE_UP, COMMIT):
            self.hold_override = self._lift()
        elif self.mode == BLIND and self.blind_hold is not None:
            self.hold_override = self.blind_hold
        if self.mode == BLIND:
            if now >= self.blind_until:
                self._enter(DONE, now, "through the hoop: blind pass finished on the timer")
                return np.zeros(6)
            return self._horizontal(now, self._heading_rate(self.blind_yaw), plan.commit_N)
        s = self.sighting
        if self.mode == BACK_OUT:
            if (self._fresh(now) and s.t > self.mode_since and s.fill <= plan.standoff_size[1]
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
        if self.mode == LINE_UP:
            return self._line_up(now, yaw, s)
        return self._commit(now, yaw, s)

    def _lost(self, now):
        s, plan = self.sighting, self.plan
        self.heaving_since = None
        hold = self._heading_rate(self.goal_yaw)
        if self.mode == COMMIT and s is not None and s.fill >= plan.blind_clipped_size:
            return self._start_blind(now, "hoop filled the frame and the network lost it: blind pass")
        if (self.mode in (POINT, LINE_UP, COMMIT) and s is not None and s.has_opening
                and s.fill >= plan.commit_close_size and abs(s.elevation) < math.radians(plan.commit_close_deg)):
            return self._start_blind(now, f"hoop lost at {s.fill:.0%} of the frame, level with the opening: "
                                          f"blind pass on its heading")
        if s is not None and s.fill >= plan.standoff_size[1] and self.mode in (POINT, LINE_UP, COMMIT):
            self._enter(BACK_OUT, now, "hoop lost while close: backing out to see all of it")
            return self._horizontal(now, hold, -plan.backup_N)
        self._enter(LOST, now, "hoop out of view: holding heading")
        return self._horizontal(now, hold, 0.0)

    def _range_surge(self, size, pointing, toward_N):
        low, high = self.plan.standoff_size
        if size > high:
            return -self.plan.range_N
        if size < low and pointing:
            return toward_N
        return 0.0

    def _point(self, now, yaw, s):
        plan = self.plan
        error = wrap_pi(self.goal_yaw - yaw)
        steady = not self.braking and abs(self.rate) < math.radians(plan.surge_max_rate_dps)
        pointing = abs(error) < math.radians(plan.align_deg) and steady
        surge = self._range_surge(s.fill, pointing, plan.approach_N * min(1.0, 2.0 - 2.0 * abs(error) / math.radians(
            plan.align_deg)))
        close = self._close_and_centred(s, error)
        ok = close or (abs(error) < math.radians(plan.point_deg) and abs(s.elevation) < math.radians(plan.point_deg)
                       and plan.standoff_size[0] * 0.8 <= s.fill <= plan.standoff_size[1] * 1.2)
        if self._count(ok) >= plan.settle_frames:
            self.settled, self.counted_t = 0, None
            self.burst_axis = None
            if close:
                self._enter(COMMIT, now, f"close ({s.fill:.0%} of the frame) and centred on the opening: going through")
            else:
                self._enter(LINE_UP, now, "pointing at the opening at the stand-off: lining up with the axis")
        return self._horizontal(now, self._heading_rate(self.goal_yaw), surge)

    def _lift(self):
        """Vertical push from POINT on, + down: the height hold plus PD on the offset, never down, at most
        point_lift_N up."""
        plan = self.plan
        hold = plan.buoyancy_N + self.trim_N
        if self.z is None:
            return min(hold, 0.0)
        push = hold + plan.point_kp_N_per_m * self.z + plan.point_kd_N_per_m_s * self.z_rate
        return float(np.clip(push, -plan.point_lift_N, 0.0))

    def line_error(self):
        """Line of sight minus axis heading, rad: + when the vehicle sits to port of the axis line."""
        return wrap_pi(self.goal_yaw - self.axis_yaw)

    def lateral_m(self):
        """Camera distance to starboard of the axis line, from the axis heading and the range."""
        return -self.sighting.range_m * math.sin(self.line_error())

    def _burst(self, now, wants):
        """Which axis runs now: heave, sway or None (turn and range). One at a time, for the 3-thruster
        limit; an axis keeps its turn while it still wants it, for at most burst_max_s."""
        plan = self.plan
        current = self.burst_axis
        held = now - self.burst_since
        off = abs(wrap_pi(self.goal_yaw - self.stab.attitude.yaw)) > math.radians(plan.burst_heading_deg)
        if off:
            # T1 and T2 are off during a burst, so the vehicle drifts in yaw: turn back before the hoop leaves
            # the view, and start a fresh turn share
            chosen, self.turn_due = None, True
            if current is not None:
                self.burst_axis, self.burst_since = None, now
            elif held >= plan.turn_s:
                self.burst_since = now
            return chosen
        if current is not None and current in wants and held < plan.burst_max_s:
            return current
        if current is None and self.turn_due and held < plan.turn_s:
            return None  # the turn's own share after a long burst: re-point at the opening
        others = [axis for axis in wants if axis != current]
        if current is not None and held >= plan.burst_max_s and not others:
            chosen, self.turn_due = None, True  # nothing else waits: the turn gets its share
        else:
            chosen, self.turn_due = (others[0] if others else None), False
        if chosen != current:
            self.burst_axis, self.burst_since = chosen, now
            self.heave_pulse.reset()
            self.sway_pulse.reset()
        return chosen

    def _wants(self, axis, offset, rate, start, stop):
        if offset is None:
            return False
        if self.burst_axis == axis:
            return abs(offset) > stop or abs(rate) > self.plan.settle_m_s
        return abs(offset) > start

    def _fine_sway(self, now):
        plan = self.plan
        force = -(plan.y_kp_N_per_m * self.y + plan.y_kd_N_per_m_s * self.y_rate)  # toward the axis line
        return self._lateral(now, float(np.clip(force, -plan.sway_N, plan.sway_N)))

    def _line_up(self, now, yaw, s):
        plan = self.plan
        if s.clipped or not s.has_opening:
            if self._close_and_centred(s, wrap_pi(self.goal_yaw - yaw)):
                if self._count(True) >= plan.settle_frames:
                    self.burst_axis = None
                    self._enter(COMMIT, now, f"close ({s.fill:.0%} of the frame) and centred on the opening: "
                                             f"going through")
                return self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)
            if self._opening_lost(now):
                self._enter(BACK_OUT, now, f"no opening for {plan.opening_wait_s:g} s: backing out to see all of it")
                return self._horizontal(now, self._heading_rate(self.goal_yaw), -plan.backup_N)
            self._count(False)
            self.burst_axis = None
            self.heave_pulse.reset()
            self.sway_pulse.reset()
            self.surge_pulse.reset()
            return self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)

        wants = ["sway"] if self._wants("sway", self.y, self.y_rate, plan.y_start_m, plan.y_stop_m) else []
        if self._burst(now, wants) is not None:
            self._count(False)
            return self._fine_sway(now)
        error = wrap_pi(self.goal_yaw - yaw)
        pointing = (abs(error) < math.radians(plan.aim_deg) and not self.braking
                    and abs(self.rate) < math.radians(plan.lineup_rate_dps))
        surge = self._range_surge(s.fill, pointing, plan.range_N)
        if now - self.mode_since > plan.lineup_patience_s:
            ok = (pointing and (self.y is None or abs(self.y) < 2 * plan.y_ready_m) and abs(self.z) < 2 * plan.z_ready_m
                  and s.fill >= plan.standoff_size[0])
        else:
            ok = (pointing and self.y is not None and abs(self.y) < plan.y_ready_m and abs(self.z) < plan.z_ready_m
                  and self.trim_ready(2.0 if now - self.mode_since > plan.trim_wait_s else 1.0)
                  and plan.standoff_size[0] <= s.fill <= plan.standoff_size[1])
        ok = ok or self._close_and_centred(s, error)
        if self._count(ok) >= plan.settle_frames:
            self.lined_up = True
            if plan.no_commit:
                self._enter(DONE, now, "lined up with the hoop axis at the stand-off; --hoop-no-commit stops here")
                return np.zeros(6)
            self.burst_axis = None
            self._enter(COMMIT, now, f"lined up ({self.y * 1000:+.0f} mm off the axis, "
                                     f"{self.z * 1000:+.0f} mm off its height): going through")
        return self._horizontal(now, self._heading_rate(self.goal_yaw), surge)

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
        self.blind_hold = self._lift()
        self.blind_until = now + (s.range_m + plan.rear_clearance_m) / plan.pass_speed_m_s
        self.heaving_since = None
        self._enter(BLIND, now, reason + f" for {self.blind_until - now:.1f} s")
        return self._horizontal(now, self._heading_rate(self.blind_yaw), plan.commit_N)

    # Log and video -----------------------------------------------------------------------

    def phase_text(self):
        if (self.stab.last_step or 0.0) < self.sonar_burst_until:
            return f"{self.mode} | heave to search height (sonar)"
        if self.mode not in self.approach_phases:
            return super().phase_text()
        text = self.mode
        if self.sway_sent:
            text += " sway " + ("starboard" if self.sway_sent > 0 else "port")
        elif self.heave_sent:
            text += " heave " + ("down" if self.heave_sent > 0 else "up")
        elif self.surge_sent:
            text += " forward" if self.surge_sent > 0 else " back"
        if self.mode == LINE_UP and self.axis_yaw is not None and self.goal_yaw is not None:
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
                    height_off_m=None if self.z is None else round(self.z, 4), burst=self.burst_axis,
                    height_trim_N=round(self.trim_N, 4), height_trim_ready=self.trim_ready(),
                    sway_sent_N=round(self.sway_sent, 3), backups=self.backups, lined_up=self.lined_up,
                    floor_height_m=None if self.sonar.height(self.stab.last_step or 0.0) is None
                    else round(self.sonar.height(self.stab.last_step or 0.0)[1], 3),
                    floor_sonar=self.sonar_reason, floor_sonar_counts=dict(self.sonar.counts),
                    sonar_heave=(self.stab.last_step or 0.0) < self.sonar_burst_until,
                    blind_left_s=None if self.blind_until is None or self.mode != BLIND
                    else round(self.blind_until - (self.stab.last_step or 0.0), 2))
