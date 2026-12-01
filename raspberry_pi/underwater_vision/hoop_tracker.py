"""Follow a fitted hoop. Weak frames are carried briefly, never reported as valid."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .hoop import FitConfig, HoopModel, HoopPose, fit_hoop


@dataclass(frozen=True)
class HoopTrackerConfig:
    weak_support: float = .7
    max_weak_s: float = .3
    max_gap_s: float = .25
    confirm_frames: int = 3
    max_axis_step_deg: float = 15.
    max_center_step: float = .25  # fraction of range, after motion prediction


@dataclass
class HoopState:
    state: str  # unknown, candidate or confirmed
    phase: str
    fit: object = None


class HoopTracker:
    def __init__(self, camera, model=HoopModel(), config=HoopTrackerConfig(), fit_config=FitConfig()):
        self.camera, self.model, self.config, self.fit_config = camera, model, config, fit_config
        self.weak_config = FitConfig(**{**fit_config.__dict__, 'min_support': config.weak_support})
        self.reset()

    def reset(self):
        self.pose = self.time = self.good_time = self.gray = None
        self.valid_frames = 0

    def _shift(self, gray):
        """Median image motion since the last frame, in pixels."""
        points = cv2.goodFeaturesToTrack(self.gray, 200, .01, 8)
        if points is None:
            return 0., 0.
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, points, None, winSize=(31, 31), maxLevel=4)
        delta = (moved - points)[status.ravel() == 1].reshape(-1, 2)
        scale = self.camera.size[0] / gray.shape[1]
        return tuple(np.median(delta, axis=0) * scale) if len(delta) >= 15 else (0., 0.)

    def update(self, image, time, start=None):
        """start seeds acquisition; it is ignored while a hoop is being followed."""
        if not math.isfinite(time) or (self.time is not None and time <= self.time):
            raise ValueError('Timestamps must be finite and increasing')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (640, round(640 * gray.shape[0] / gray.shape[1])))
        if self.time is not None and time - self.time > self.config.max_gap_s:
            self.pose = None
            self.valid_frames = 0
        following = self.pose is not None
        fit = None
        if following:
            dx, dy = self._shift(gray)
            x, y, z = self.pose.center
            guess = HoopPose((x + dx * z / self.camera.fx, y + dy * z / self.camera.fy, z), self.pose.yaw, self.pose.elevation)
            fit = fit_hoop(image, guess, self.camera, self.model, self.weak_config, acquire=False)
            if fit is not None and not self._continuous(fit.pose, guess):
                fit = None
        elif start is not None:
            fit = fit_hoop(image, start, self.camera, self.model, self.fit_config)
        self.time, self.gray = time, gray
        if fit is None or not fit.accepted:
            self.pose = None
            self.valid_frames = 0
            return HoopState('unknown', 'LOST' if following else 'SEARCH')
        strong = fit.visible_support >= self.fit_config.min_support
        if strong:
            self.good_time = time
        elif time - self.good_time > self.config.max_weak_s:
            self.pose = None
            self.valid_frames = 0
            return HoopState('unknown', 'LOST')
        else:
            fit.axis_valid = False
        self.pose = fit.pose
        self.valid_frames += fit.axis_valid
        confirmed = fit.axis_valid and self.valid_frames >= self.config.confirm_frames
        return HoopState('confirmed' if confirmed else 'candidate', fit.phase, fit)

    def _continuous(self, pose, guess):
        step = np.linalg.norm(np.subtract(pose.center, guess.center))
        angle = math.degrees(math.acos(np.clip(float(pose.axis @ guess.axis), -1, 1)))
        return step <= self.config.max_center_step * guess.center[2] and angle <= self.config.max_axis_step_deg
