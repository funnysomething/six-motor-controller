"""The hoop as a 2D target for steering: where its opening is, how big it looks, and the rim parallax.

This replaces the cylinder solver as what the hoop mission steers on. It needs one hoop mask in one frame:
any of the three hoop classes starts a target, and the opening comes from the hoop_opening mask or, when
that class is missing, from the hole inside the ring of band masks.

Parallax: the camera sees the near rim as the outer outline and the far rim, 110 mm behind it, as the edge
of the opening. With the camera a distance x off the hoop axis, the opening's centre sits x/R of the ring's
width away from the outline's centre, at any range (R is the hoop radius). Positive x is image right,
positive y image down: a camera to the right of the axis line sees the opening shifted right.

The network segments the inner wall of the band (hoop_inside) but rarely the outer wall. Well off the axis,
the outer wall hides the inner wall on the near side, so only a crescent of band is left and the outline
stops at the opening's edge on that side. Parallax then saturates near 1 however far off the axis the camera
is. ring_coverage, the share of directions around the opening with band just outside it, tells the two
cases apart: under about 0.75 the parallax gives the side of the axis the camera is on, not how far.

All geometry runs on masks shrunk 4 times, which is about the network's own mask resolution (its
prototypes are a quarter of the 640x480 input).
"""

from dataclasses import asdict, dataclass
import math
from typing import Optional

import cv2
import numpy as np

HOOP_CLASSES = ('hoop_inside', 'hoop_outside', 'hoop_opening')
SCALE = 4


@dataclass(frozen=True)
class HoopTarget:
    center_px: tuple  # aim point in frame pixels: the opening's centre, or the outline's without an opening
    source: str  # 'opening' (the opening class), 'hole' (the ring's hole) or 'band' (no opening found)
    size: float  # outline diameter (the longer axis) over frame width
    outer_px: tuple  # outline ellipse: centre x, centre y, half-width, half-height, in frame pixels
    opening_px: Optional[tuple]  # the same for the opening, or None
    parallax: Optional[tuple]  # (x/R, y/R), or None when either outline is clipped or the ring is too thin
    clipped: tuple  # frame edges the outline touches
    score: float  # best network score among the masks used
    ring_coverage: Optional[float] = None  # share of directions around the opening with band outside it

    def to_dict(self):
        out = asdict(self)
        for key in ('center_px', 'outer_px', 'opening_px', 'parallax'):
            if out[key] is not None:
                out[key] = [round(float(v), 4 if key == 'parallax' else 1) for v in out[key]]
        out['size'] = round(self.size, 4)
        out['score'] = round(self.score, 3)
        if self.ring_coverage is not None:
            out['ring_coverage'] = round(self.ring_coverage, 3)
        out['clipped'] = list(self.clipped)
        return out


def _shrink(mask, size):
    return cv2.resize(mask.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 127


def _largest(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return None, 0
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == k, int(stats[k, cv2.CC_STAT_AREA])


def _holes(region):
    """Pixels enclosed by region that are not part of it. A hole open to the frame edge is not enclosed."""
    h, w = region.shape
    flood = np.ones((h + 2, w + 2), np.uint8)  # a background border joins every gap open to the frame edge
    flood[1:-1, 1:-1] = ~region
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 0)
    return flood[1:-1, 1:-1] > 0


def _edges(region):
    sides = (('left', region[:, 0]), ('top', region[0, :]), ('right', region[:, -1]), ('bottom', region[-1, :]))
    return tuple(name for name, line in sides if line.any())


def _outline(region):
    """(cx, cy, half-width, half-height) in shrunk pixels, from an ellipse through the boundary points that are
    not on the frame edge; the bounding box when too few remain or the fit is implausible."""
    h, w = region.shape
    ys, xs = np.nonzero(region)
    box = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2,
           (xs.max() - xs.min() + 1) / 2, (ys.max() - ys.min() + 1) / 2)
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return box
    points = max(contours, key=len).reshape(-1, 2)
    inside = (points[:, 0] > 0) & (points[:, 0] < w - 1) & (points[:, 1] > 0) & (points[:, 1] < h - 1)
    points = points[inside]
    if len(points) < 12:
        return box
    (cx, cy), (a, b), angle = cv2.fitEllipse(points.astype(np.float32))
    t = math.radians(angle)
    rx = math.hypot(a / 2 * math.cos(t), b / 2 * math.sin(t))
    ry = math.hypot(a / 2 * math.sin(t), b / 2 * math.cos(t))
    plausible = (-w < cx < 2 * w and -h < cy < 2 * h and 0 < rx < 2 * w and 0 < ry < 2 * h
                 and rx >= box[2] * 0.8 and ry >= box[3] * 0.8)  # an ellipse at least covers what is seen
    return (cx, cy, rx, ry) if plausible else box


def _coverage(band, ellipse, rays=16, reach=(1.08, 1.6)):
    """Share of rays from the opening's centre that meet band just outside the opening's ellipse."""
    h, w = band.shape
    cx, cy, rx, ry = ellipse
    hits = 0
    for k in range(rays):
        a = 2 * math.pi * k / rays
        for f in np.linspace(reach[0], reach[1], 6):
            x, y = int(round(cx + f * rx * math.cos(a))), int(round(cy + f * ry * math.sin(a)))
            if 0 <= x < w and 0 <= y < h and band[y, x]:
                hits += 1
                break
    return hits / rays


def _full(ellipse):
    cx, cy, rx, ry = ellipse
    return ((cx + .5) * SCALE - .5, (cy + .5) * SCALE - .5, rx * SCALE, ry * SCALE)


def extract(found, frame_size, min_area=.003, min_opening=.0015, min_ring_px=3.):
    """found: decoded detections (name, score, mask). Returns a HoopTarget or None.

    min_area and min_opening are fractions of the frame. Reflections are not handled: in the tank the
    hoop's reflections are rare (2026-12-09).
    """
    hoop = [d for d in found if d.name in HOOP_CLASSES]
    if not hoop:
        return None
    w, h = frame_size
    small = (max(w // SCALE, 1), max(h // SCALE, 1))
    masks = [(d, _shrink(d.mask, small)) for d in hoop]
    union = np.zeros((small[1], small[0]), bool)
    for _, m in masks:
        union |= m
    region, area = _largest(union)
    if region is None or area < min_area * union.size:
        return None
    score = max(d.score for d, m in masks if (m & region).any())
    opening_class = np.zeros_like(union)
    for d, m in masks:
        if d.name == 'hoop_opening':
            opening_class |= m
    opening, opening_area = _largest(opening_class & region)
    source = 'opening'
    if opening is None or opening_area < min_opening * union.size:
        opening, opening_area = _largest(_holes(region))
        source = 'hole'
        if opening is None or opening_area < min_opening * union.size:
            opening, source = None, 'band'
    whole = region | _holes(region) | (opening if opening is not None else False)
    clipped = _edges(whole)
    outer = _full(_outline(whole))
    inner = _full(_outline(opening)) if opening is not None else None
    parallax = coverage = None
    if inner is not None and not clipped and not _edges(opening):
        coverage = _coverage(region & ~opening, _outline(opening))
        ring_x, ring_y = outer[2] - inner[2], outer[3] - inner[3]
        if ring_x >= min_ring_px and ring_y >= min_ring_px:
            parallax = (float(np.clip((inner[0] - outer[0]) / ring_x, -1.5, 1.5)),
                        float(np.clip((inner[1] - outer[1]) / ring_y, -1.5, 1.5)))
    center = inner[:2] if inner is not None else outer[:2]
    return HoopTarget(center_px=tuple(float(v) for v in center), source=source,
                      size=float(2 * max(outer[2], outer[3]) / w), outer_px=tuple(float(v) for v in outer),
                      opening_px=None if inner is None else tuple(float(v) for v in inner), parallax=parallax,
                      clipped=clipped, score=float(score), ring_coverage=coverage)
