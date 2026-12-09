"""A pinhole view of the paper hoop as the segmentation network would mask it, for tests.

The visible hoop is the union of the near and far rim disks; the opening is where they overlap; the band
(hoop_inside) is the rest. Body axes: X forward, Y starboard, Z down, so image u = f Y / X, v = f Z / X.
"""

import math

import cv2
import numpy as np

from raspberry_pi.underwater_vision.segmentation import Detection

RADIUS, DEPTH = .1524, .110


def rims(centre, axis, radius=RADIUS, depth=DEPTH, count=96):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    up = np.array([0., 0., 1.]) if abs(axis[2]) < .9 else np.array([1., 0., 0.])
    u = np.cross(axis, up)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angles = np.linspace(0, 2 * math.pi, count, endpoint=False)
    ring = radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)
    centre = np.asarray(centre, float)
    return [centre + s * depth / 2 * axis + ring for s in (-1, 1)]


def render(camera, R_wb, centre, axis, focal, size=(1280, 960), score=.8):
    """Detections for a hoop seen from camera (world position) with body-to-world rotation R_wb.

    Returns [] when the hoop is behind the camera or fully out of frame.
    """
    w, h = size
    disks = []
    for points in rims(centre, axis):
        body = (points - np.asarray(camera, float)) @ np.asarray(R_wb, float)  # rows: R.T @ p
        if (body[:, 0] < .03).any():
            return []
        uv = np.column_stack((w / 2 + focal * body[:, 1] / body[:, 0], h / 2 + focal * body[:, 2] / body[:, 0]))
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(uv * 4).astype(np.int32)], 1, shift=2)
        disks.append(mask.astype(bool))
    opening = disks[0] & disks[1]
    band = (disks[0] | disks[1]) & ~opening
    found = []
    for name, mask in (('hoop_inside', band), ('hoop_opening', opening)):
        if mask.any():
            ys, xs = np.nonzero(mask)
            found.append(Detection(name, score, (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())), mask))
    return found
