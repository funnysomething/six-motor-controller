"""Carry a real/reflection decision between frames without inventing one."""

from dataclasses import dataclass
import math

from .reflections import REAL, REFLECTION, UNDECIDED, classify_pairs


@dataclass(frozen=True)
class TrackerConfig:
    confirm_votes: int = 2
    max_missing_s: float = .35
    max_center_step: float = .6  # fraction of the previous height, per 0.1 s
    max_center_distance: float = 1.2
    max_size_ratio: float = 1.6
    max_saturation_change: float = 25.
    expire_s: float = .2

    def __post_init__(self):
        if self.confirm_votes < 1 or min(self.max_missing_s, self.max_center_step, self.max_center_distance,
                                         self.max_saturation_change, self.expire_s) <= 0 or self.max_size_ratio < 1:
            raise ValueError('Invalid tracker limits')


@dataclass
class Track:
    id: int
    blob: object
    time: float
    real: int = 0
    reflection: int = 0
    label: str = UNDECIDED


class StatueTracker:
    """A label needs repeated evidence; contradicting evidence removes it."""

    def __init__(self, config=TrackerConfig()):
        self.config = config
        self.tracks = []
        self.time = None
        self.next_id = 1

    def _cost(self, track, blob, dt):
        c = self.config
        step = math.dist(track.blob.center, blob.center) / max(track.blob.height, 1)
        limit = min(c.max_center_distance, c.max_center_step * max(1., dt / .1))
        ratio = max(blob.area, track.blob.area) / max(min(blob.area, track.blob.area), 1)
        if (step > limit or ratio > c.max_size_ratio ** 2 or
                abs(blob.saturation - track.blob.saturation) > c.max_saturation_change):
            return None
        return step

    def update(self, blobs, time, labels=None):
        """Return [(blob, Track)] for this frame. labels defaults to the pair rule."""
        if not math.isfinite(time) or (self.time is not None and time <= self.time):
            raise ValueError('Timestamps must be finite and increasing')
        labels = classify_pairs(blobs) if labels is None else labels
        if len(labels) != len(blobs):
            raise ValueError('One label per blob required')
        self.tracks = [t for t in self.tracks if time - t.time <= self.config.max_missing_s]
        costs = sorted((cost, ti, bi) for ti, t in enumerate(self.tracks) for bi, b in enumerate(blobs)
                       if (cost := self._cost(t, b, time - t.time)) is not None)
        matched, used = {}, set()
        for _, ti, bi in costs:
            if ti not in used and bi not in matched:
                matched[bi] = self.tracks[ti]
                used.add(ti)
        self.time = time
        result = []
        for index, (blob, vote) in enumerate(zip(blobs, labels)):
            track = matched.get(index)
            if track is None:
                track = Track(self.next_id, blob, time)
                self.next_id += 1
                self.tracks.append(track)
            track.blob, track.time = blob, time
            self._vote(track, vote)
            result.append((blob, track))
        return result

    def _vote(self, track, vote):
        need = self.config.confirm_votes
        if vote == REAL:
            track.real, track.reflection = min(track.real + 1, need), 0
        elif vote == REFLECTION:
            track.reflection, track.real = min(track.reflection + 1, need), 0
        # No evidence keeps the current count: a followed object stays what it was.
        track.label = REAL if track.real >= need else REFLECTION if track.reflection >= need else UNDECIDED

    def target(self, now):
        """The confirmed statue, or None if missing, ambiguous or stale."""
        if self.time is None or not 0 <= now - self.time <= self.config.expire_s:
            return None
        real = [t for t in self.tracks if t.label == REAL and t.time == self.time]
        return real[0] if len(real) == 1 else None
