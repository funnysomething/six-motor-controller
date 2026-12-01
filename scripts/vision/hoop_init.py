"""Start the hoop pose solver from predicted region masks (redesign 4.2 border rules)."""

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raspberry_pi.underwater_vision.hoop import HoopModel  # noqa: E402
from scripts.vision.hoop_labels import fit_clicks  # noqa: E402


def _border(a, b, reach):
    """Pixels of a that lie within reach of b."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    edge = a.astype(np.uint8) - cv2.erode(a.astype(np.uint8), np.ones((3, 3), np.uint8))
    return (edge > 0) & (cv2.dilate(b.astype(np.uint8), kernel) > 0)


def _sample(mask, count, margin):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    keep = (xs > margin) & (xs < w - margin) & (ys > margin) & (ys < h - margin)
    points = np.column_stack((xs[keep], ys[keep])).astype(float)
    if len(points) <= count:
        return points
    center = points.mean(0)
    order = np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    return points[order[np.linspace(0, len(points) - 1, count).astype(int)]]


def rim_points(inside, outside, opening, reach=6, count=16):
    """(near, far) rim samples from region borders. Masks are boolean and same size."""
    hoop = inside | outside | opening
    background = ~cv2.morphologyEx(hoop.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    near = _border(opening, outside, reach) | _border(inside, background, reach) | _border(inside, outside, reach)
    far = _border(opening, inside, reach)
    margin = reach + 2
    return _sample(near, count, margin), _sample(far, count, margin)


def start_pose(inside, outside, opening, camera, model=HoopModel(), max_rms=12.):
    """(pose, rms) or None when the regions do not show both rims of one hoop."""
    near, far = rim_points(inside, outside, opening)
    if len(near) < 8 or len(far) < 6:
        return None
    try:
        pose, _, rms = fit_clicks(near, far, camera, model)
    except (ValueError, np.linalg.LinAlgError):
        return None
    return (pose, rms) if rms <= max_rms else None
