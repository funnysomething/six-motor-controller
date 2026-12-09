"""Height above the tank floor from the down sonar, when it answers and the answer makes sense.

The sonars are unreliable: on 2026-12-07 and 12-08 the down sonar gave a valid echo on under 20% of its
pings. So this keeps only readings that pass every check below, and says nothing when none do: a mission
that uses it must carry on as if there were no sonar.

A reading is used only if it is
    fresh       measured under max_age_s ago, and newer than the last reading seen;
    level       taken with the vehicle tilted under max_tilt_deg, since the beam is 7.5 deg wide;
    possible    giving a height between min_height_m and the water depth;
    confirmed   the first height needs two readings within confirm_s that agree to jump_m. After that a
                reading must lie within jump_m plus max_speed_m_s times the time since the last accepted
                one. Two readings in a row that agree with each other but not with the track replace it,
                so one bad first echo cannot lock the real floor out.

Height is of the vehicle's centre: the range plus the sensor's 95 mm below the centre, times the cosine
of the tilt.
"""

from dataclasses import dataclass
import math


@dataclass
class SonarHeightConfig:
    sensor_below_centre_m: float = 0.095  # params sonar.positions_m for the down sonar
    max_age_s: float = 1.0
    max_tilt_deg: float = 8.0
    min_height_m: float = 0.02 + 0.095  # the SEN0598's 2 cm minimum range plus its depth below the centre
    max_height_m: float = 0.91  # water depth
    confirm_s: float = 4.0
    jump_m: float = 0.04
    max_speed_m_s: float = 0.05  # vertical speed allowed between readings; a heave burst reaches about this
    hold_s: float = 8.0  # a height this old is no longer used


class SonarHeight:
    def __init__(self, config=None):
        self.config = config or SonarHeightConfig()
        self.track = None  # (measured_at, height) of the last accepted reading
        self.pending = None  # (measured_at, height): a candidate waiting for a second, agreeing reading
        self.last_seen_at = -math.inf
        self.counts = dict(accepted=0, no_echo=0, stale=0, repeat=0, tilted=0, impossible=0, unconfirmed=0, jump=0)

    def add(self, measured_at, range_m, tilt_rad, now):
        """One sonar report. Returns the reason it was or was not used (a key of counts)."""
        c = self.config
        if range_m is None:
            return self._count("no_echo")
        if not math.isfinite(range_m) or now - measured_at > c.max_age_s:
            return self._count("stale")
        if measured_at <= self.last_seen_at:
            return self._count("repeat")
        self.last_seen_at = measured_at
        if abs(tilt_rad) > math.radians(c.max_tilt_deg):
            return self._count("tilted")
        height = (range_m + c.sensor_below_centre_m) * math.cos(tilt_rad)
        if not c.min_height_m <= height <= c.max_height_m:
            return self._count("impossible")
        if self.track is not None and measured_at - self.track[0] > c.hold_s:
            self.track = None  # too old to judge a new reading against
        if self.track is None or not self._agrees(self.track, measured_at, height):
            pending = self.pending
            if pending is not None and measured_at - pending[0] <= c.confirm_s and self._agrees(
                    pending, measured_at, height):
                self.track, self.pending = (measured_at, height), None
                return self._count("accepted")
            self.pending = (measured_at, height)
            return self._count("unconfirmed" if self.track is None else "jump")
        self.track, self.pending = (measured_at, height), None
        return self._count("accepted")

    def height(self, now):
        """(measured_at, height) of the last accepted reading, or None when there is none or it is too old."""
        if self.track is None or now - self.track[0] > self.config.hold_s:
            return None
        return self.track

    def _agrees(self, reference, measured_at, height):
        c = self.config
        return abs(height - reference[1]) <= c.jump_m + c.max_speed_m_s * max(0.0, measured_at - reference[0])

    def _count(self, reason):
        self.counts[reason] += 1
        return reason
