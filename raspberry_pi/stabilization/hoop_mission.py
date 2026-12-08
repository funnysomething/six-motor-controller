"""Search for a hoop, align to the cylinder axis, and make one straight pass."""

from dataclasses import dataclass
import math

import numpy as np

from .mathutil import wrap_pi
from .statue_approach import APPROACH, DONE, SCAN, SINK, ApproachPlan, Pulser, StatueApproach


PASS = "PASS"


@dataclass
class HoopPlan(ApproachPlan):
    sweep_deg: tuple = (180.0,)  # cover all headings before repeating the sweep
    pose_age_s: float = 0.6
    center_tolerance_m: float = 0.012
    axis_tolerance_deg: float = 3.0
    aligned_frames: int = 3
    max_axis_bearing_deg: float = 18.0  # leave margin inside the camera's 53 deg field of view
    pass_range_m: float = 0.45
    surge_N: float = 0.40
    sway_N: float = 0.20
    pass_speed_m_s: float = 0.10  # estimated average speed under surge_N
    rear_clearance_m: float = 0.53  # 0.42 m hull, 0.055 m half band, about 0.05 m margin


class HoopMission(StatueApproach):
    """Reuse the camera startup, sweep, and thrust controllers for hoop navigation."""

    active_phases = (SCAN, SINK, APPROACH, PASS)
    approach_phases = (APPROACH, PASS)
    timeout_result = "hoop passage incomplete"

    def __init__(self, stabilizer, vision, plan=None):
        super().__init__(stabilizer, vision, plan or HoopPlan())
        self.hoop_t = None
        self.hoop_pose = None
        self.last_aligned_t = None
        self.aligned = 0
        self.pass_until = None
        self.sway_pulse = Pulser(self.plan.min_push_N, self.plan.pulse_s)

    def _on_frame(self, now, message):
        if self.mode not in (SCAN, APPROACH):
            return
        sample = message.get("hoop")
        if not isinstance(sample, dict):
            return
        try:
            t = float(sample["t"])
            if not math.isfinite(t) or t > now or (self.hoop_t is not None and t <= self.hoop_t):
                return
            self.hoop_t = t
            self.hoop_pose = None
            if sample.get("state") != "confirmed" or sample.get("axis_valid") is not True:
                self.aligned = 0
                return
            x, y, z = map(float, sample["center_m"])
            ax, ay, az = map(float, sample["axis"])
        except (KeyError, ValueError, TypeError, OverflowError):
            self.aligned = 0
            return
        if not all(map(math.isfinite, (x, y, z, ax, ay, az))) or z <= 0 or az <= 0 or now - t > self.plan.pose_age_s:
            self.aligned = 0
            return
        frame_yaw = self._yaw_at(t)
        self.hoop_pose = (x, y, z, frame_yaw, math.atan2(ay, math.hypot(ax, az)))
        self.goal_yaw = wrap_pi(frame_yaw + math.atan2(ax, az))
        if self.mode == SCAN:
            self.aligned = 0
            self._enter(APPROACH, now, "hoop found: aligning with the opening")

    def step(self, now, health):
        if self.mode == PASS and (health.imu_age_s > self.plan.imu_timeout_s or not health.link_ok
                                  or now - self.last_message_at > self.plan.vision_gap_s):
            self.abort(now, "hoop passage interrupted by lost camera, IMU or motor link")
        return super().step(now, health)

    def _approach(self, now, yaw):
        plan = self.plan
        heading_error = wrap_pi(self.goal_yaw - yaw)
        roll, pitch, _ = self.stab.attitude.euler
        tilt = max(abs(roll), abs(pitch))
        if self.mode == PASS:
            if max(abs(heading_error), tilt) > math.radians(10):
                self.abort(now, "hoop passage lost heading or level")
                return np.zeros(6)
            if now >= self.pass_until:
                self._enter(DONE, now, "hoop passage finished by timed estimate")
                return np.zeros(6)
            return self._horizontal(now, self._heading_rate(self.goal_yaw), plan.surge_N)

        if self.hoop_pose is None or now - self.hoop_t > plan.pose_age_s:
            self.aligned = 0
            self.surge_pulse.reset()
            self.sway_pulse.reset()
            if now - self.hoop_t > plan.lost_s:
                self._start_scan(now, yaw, 1.0, 0.0, "hoop lost: sweeping to reacquire")
            return self._horizontal(now, 0.0, 0.0)

        x, down, z, frame_yaw, axis_down = self.hoop_pose
        delta = wrap_pi(frame_yaw - yaw)
        right = x * math.cos(delta) + z * math.sin(delta)
        forward = z * math.cos(delta) - x * math.sin(delta)
        tolerance = math.radians(plan.axis_tolerance_deg)
        bearing = math.atan2(right, forward)
        if abs(wrap_pi(heading_error - bearing)) > math.radians(plan.max_axis_bearing_deg):
            # Keep the hoop in view while moving sideways onto the approach line.
            self.aligned = 0
            self.surge_pulse.reset()
            extra = self._horizontal(now, self._heading_rate(wrap_pi(yaw + bearing)), 0.0)
            if abs(bearing) < tolerance and abs(self.rate) < tolerance and tilt < tolerance:
                cross_track = right * math.cos(heading_error) - forward * math.sin(heading_error)
                extra[1] = self._sway(now, cross_track)
            else:
                self.sway_pulse.reset()
            return extra
        square = abs(heading_error) < tolerance and abs(self.rate) < tolerance and not self.braking
        level = tilt < tolerance and abs(axis_down - pitch) < tolerance
        centered = math.hypot(right, down) < plan.center_tolerance_m
        if not (square and centered and level):
            self.aligned = 0
            self.surge_pulse.reset()
            if square and tilt < tolerance and abs(down) >= plan.center_tolerance_m / math.sqrt(2):
                self.sway_pulse.reset()
                return self._vertical(now, float(np.clip(5 * down, -plan.heave_up_N, plan.heave_N)))
            extra = self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)
            if square and tilt < tolerance:
                extra[1] = self._sway(now, right)
            else:
                self.sway_pulse.reset()
            return extra

        self.sway_pulse.reset()
        if self.hoop_t != self.last_aligned_t:
            self.last_aligned_t = self.hoop_t
            self.aligned += 1
        if self.aligned < plan.aligned_frames:
            self.surge_pulse.reset()
            return self._horizontal(now, self._heading_rate(self.goal_yaw), 0.0)
        if forward <= plan.pass_range_m:
            self.pass_until = now + (forward + plan.rear_clearance_m) / plan.pass_speed_m_s
            self._enter(PASS, now, "hoop aligned: passing straight through")
        return self._horizontal(now, self._heading_rate(self.goal_yaw), plan.surge_N)

    def _sway(self, now, error_m):
        return self.sway_pulse(now, float(np.clip(5 * error_m, -self.plan.sway_N, self.plan.sway_N)))

    def phase_text(self):
        if self.mode == APPROACH:
            return "APPROACH hoop | " + ("advancing" if self.surge else "aligning")
        return super().phase_text()

    def log_fields(self):
        fields = super().log_fields()
        fields["hoop_phase"] = fields.pop("statue_phase")
        fields.pop("statue_seen")
        return dict(fields, hoop_time=self.hoop_t, hoop_pose=self.hoop_pose,
                    hoop_aligned_frames=self.aligned, hoop_pass_until=self.pass_until)
