"""Fit a two-rim cylinder (the paper hoop) to image edges.

The solver refines a starting pose; it does not search for a hoop. Camera frame,
metres: x right, y down, z forward. The axis points away from the camera.
"""

from dataclasses import dataclass, field
import math
from typing import Optional

import cv2
import numpy as np

ANGLES = np.linspace(0, 2 * math.pi, 64, endpoint=False)


@dataclass(frozen=True)
class HoopModel:
    radius: float = .1524
    depth: float = .110  # fitted on 29 frames; see docs/underwater-cv-redesign.md section 7.2


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    size: tuple
    dist: tuple = ()
    calibration_id: Optional[str] = None  # None means not calibrated underwater

    def project(self, points):
        points = np.asarray(points, float)
        if self.dist:
            return cv2.projectPoints(points.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                     np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]]),
                                     np.array(self.dist))[0].reshape(-1, 2)
        z = np.maximum(points[:, 2], 1e-3)
        out = np.empty((len(points), 2))
        out[:, 0] = self.fx * points[:, 0] / z + self.cx
        out[:, 1] = self.fy * points[:, 1] / z + self.cy
        return out


@dataclass(frozen=True)
class HoopPose:
    """center is the middle of the band; yaw/elevation give the axis in degrees."""
    center: tuple
    yaw: float
    elevation: float

    @property
    def axis(self):
        a, b = math.radians(self.yaw), math.radians(self.elevation)
        return np.array([math.sin(a) * math.cos(b), -math.sin(b), math.cos(a) * math.cos(b)])

    def vector(self):
        return np.array([*self.center, math.radians(self.yaw), math.radians(self.elevation)], float)

    @staticmethod
    def from_vector(v):
        return HoopPose(tuple(float(x) for x in v[:3]), math.degrees(v[3]), math.degrees(v[4]))

    def mirrored(self):
        """The other orientation a single circle could not tell apart, about the line of sight."""
        sight = np.array(self.center) / np.linalg.norm(self.center)
        axis = 2 * (self.axis @ sight) * sight - self.axis
        axis = axis if axis[2] >= 0 else -axis
        return HoopPose(self.center, math.degrees(math.atan2(axis[0], axis[2])),
                        math.degrees(-math.asin(np.clip(axis[1], -1, 1))))


def axis_error_deg(a, b):
    return math.degrees(math.acos(min(1., abs(float(a.axis @ b.axis)))))


@dataclass(frozen=True)
class FitConfig:
    search_px: tuple = (32, 20, 12, 8)
    blur_sigma: float = 2.
    min_gradient: float = .8       # grey levels per pixel after blur
    huber_px: float = 3.
    inlier_px: float = 5.
    max_rms_px: float = 4.
    # Coverage counts only the part of each rim that is in frame and should be visible, so a clipped
    # hoop is not rejected for what the camera cannot see. The spread keeps a short arc from deciding the pose.
    min_near_framed: float = .6
    min_far_framed: float = .5
    min_near_span: float = .25
    min_far_span: float = .2
    # Trusting the axis needs longer arcs: on real frames, arcs spanning about a quarter of the rim
    # gave outlines on the same edges with axes up to 14 degrees apart.
    min_axis_near_span: float = .35
    min_axis_far_span: float = .3
    near_range: float = .35  # closer than this the phase is NEAR (redesign 4.4)
    # Closer than this the axis is not trusted. Off until underwater calibration makes range metric;
    # on uncalibrated real frames a 0.35 m cutoff only removed axes that agreed with the labels.
    min_axis_range: float = 0.
    min_visible: int = 20
    max_axis_sigma_deg: float = 4.
    min_support: float = .8        # 675 hoop-free trials on underwater_test1 peaked at .79
    min_axis_support: float = .82
    min_rim_ratio: float = .2      # nearly edge-on rims are just straight lines
    min_band_neutral: float = .75  # fraction of the visible band that looks like unsaturated paper
    min_band_smooth: float = .7    # fraction without texture
    min_band_area: float = .006    # of the frame
    ambiguity_ratio: float = 1.25  # alternative cost within this factor is not ruled out
    min_range: float = .15
    max_range: float = 2.5


@dataclass
class HoopFit:
    pose: HoopPose
    accepted: bool
    axis_valid: bool
    phase: str
    rms_px: float
    near_arc: float  # fraction of the full rim supported by an inlier edge
    far_arc: float
    band_neutral: float
    band_smooth: float
    visible_support: float  # inliers / samples that should be visible
    axis_sigma_deg: float
    center_sigma_m: tuple
    metric_valid: bool
    alternative: Optional[HoopPose] = None
    reasons: list = field(default_factory=list)


_COS, _SIN = np.cos(ANGLES)[:, None], np.sin(ANGLES)[:, None]


def rims(vector, model):
    """Near and far rim points, each 64x3, as a function of the pose vector.

    Called thousands of times per acquisition, so the 3-vector algebra is done on Python floats with the same
    operations, in the same order, as HoopPose.axis and np.cross: results are bit-identical, without NumPy's
    per-call overhead on tiny arrays.
    """
    a, b = math.radians(math.degrees(float(vector[3]))), math.radians(math.degrees(float(vector[4])))
    n0, n1, n2 = math.sin(a) * math.cos(b), -math.sin(b), math.cos(a) * math.cos(b)
    # np.cross([0, 1, 0], n), term by term
    u0, u1, u2 = 1. * n2 - 0. * n1, 0. * n0 - 0. * n2, 0. * n1 - 1. * n0
    norm = max(math.sqrt(u0 * u0 + u1 * u1 + u2 * u2), 1e-9)  # equals np.linalg.norm here, bit for bit
    u0, u1, u2 = u0 / norm, u1 / norm, u2 / norm
    v0, v1, v2 = n1 * u2 - n2 * u1, n2 * u0 - n0 * u2, n0 * u1 - n1 * u0  # np.cross(n, u)
    n, u, v = np.array((n0, n1, n2)), np.array((u0, u1, u2)), np.array((v0, v1, v2))
    ring = model.radius * (_COS * u + _SIN * v)
    return [vector[:3] + s * model.depth / 2 * n + ring for s in (-1, 1)]


def _rims_many(vectors, model):
    """rims for several pose vectors at once, shape (k, 2, 64, 3); each [i] equals rims(vectors[i], model)."""
    k = len(vectors)
    axes, sides, ups = (np.empty((k, 3)) for _ in range(3))
    for i, vector in enumerate(vectors):
        a, b = math.radians(math.degrees(float(vector[3]))), math.radians(math.degrees(float(vector[4])))
        n0, n1, n2 = math.sin(a) * math.cos(b), -math.sin(b), math.cos(a) * math.cos(b)
        u0, u1, u2 = 1. * n2 - 0. * n1, 0. * n0 - 0. * n2, 0. * n1 - 1. * n0
        norm = max(math.sqrt(u0 * u0 + u1 * u1 + u2 * u2), 1e-9)
        u0, u1, u2 = u0 / norm, u1 / norm, u2 / norm
        axes[i], sides[i] = (n0, n1, n2), (u0, u1, u2)
        ups[i] = (n1 * u2 - n2 * u1, n2 * u0 - n0 * u2, n0 * u1 - n1 * u0)
    centers = np.array([v[:3] for v in vectors], float).reshape(k, 3)
    ring = model.radius * (_COS[None] * sides[:, None, :] + _SIN[None] * ups[:, None, :])
    return np.stack([centers[:, None, :] + (s * model.depth / 2 * axes)[:, None, :] + ring for s in (-1, 1)], 1)


def _rim_jacobian(vector, base, normal, camera, model):
    """d(normal distance)/d(pose) for every rim sample, by forward differences of 1e-4."""
    jac = np.empty((len(base), 5))
    steps = [np.zeros(5) for _ in range(5)]
    for i in range(5):
        steps[i][i] = 1e-4
    if camera.dist:
        for i in range(5):
            moved = np.concatenate([camera.project(p) for p in rims(vector + steps[i], model)])
            jac[:, i] = ((moved - base) * normal).sum(1) / 1e-4
        return jac
    # The pinhole projection is elementwise, so projecting all five perturbed poses at once is exact.
    moved = camera.project(_rims_many([vector + step for step in steps], model).reshape(-1, 3)).reshape(5, -1, 2)
    for i in range(5):
        jac[:, i] = ((moved[i] - base) * normal).sum(1) / 1e-4
    return jac


def _measure_rims(gradient, vector, camera, model, search, config):
    """measure() on both rims in one call: (found, distance, expected, curve, normal), near rim first.

    measure works row by row, so one call on the two rims stacked equals two calls concatenated.
    """
    curves, normals, visibles = [], [], []
    for k, points in enumerate(rims(vector, model)):
        curve = camera.project(points)
        visible = points[:, 2] > .02
        if k:
            visible &= far_rim_visible(points, vector, model)
        curves.append(curve)
        normals.append(_normals(curve))
        visibles.append(visible)
    curve, normal, visible = np.concatenate(curves), np.concatenate(normals), np.concatenate(visibles)
    return (*measure(gradient, curve, normal, visible, search, config), curve, normal)


def far_rim_visible(points, vector, model):
    """A far-rim point is hidden if the sight line crosses the band wall before it."""
    n, c = HoopPose.from_vector(vector).axis, vector[:3]
    d_perp = points - np.outer(points @ n, n)
    c_perp = c - (c @ n) * n
    a = (d_perp ** 2).sum(1)
    b = -2 * d_perp @ c_perp
    e = c_perp @ c_perp - model.radius ** 2
    # One root is t=1 (the point itself); the product of the roots gives the other.
    other = e / np.maximum(a, 1e-12)
    axial = (points * other[:, None] - c) @ n
    return ~((other > 1e-6) & (other < 1 - 1e-6) & (np.abs(axial) < model.depth / 2) & (a > 0) & (b < 0))


def _normals(curve):
    tangent = np.empty_like(curve)  # np.roll(curve, -1, 0) - np.roll(curve, 1, 0)
    tangent[1:-1] = curve[2:] - curve[:-2]
    tangent[0] = curve[1] - curve[-1]
    tangent[-1] = curve[0] - curve[-2]
    normal = np.empty_like(tangent)
    normal[:, 0], normal[:, 1] = -tangent[:, 1], tangent[:, 0]
    nx, ny = normal[:, 0], normal[:, 1]
    return normal / np.maximum(np.sqrt(nx * nx + ny * ny), 1e-9)[:, None]  # np.linalg.norm(normal, axis=1)


_WINDOWS = {}


def _window(search):
    if search not in _WINDOWS:
        offsets = np.arange(-search, search + 1)
        _WINDOWS[search] = np.exp(-(offsets / search) ** 2)
    return _WINDOWS[search]


def measure(gradient, curve, normal, visible, search, config):
    """Strongest nearby step of either polarity along each normal."""
    gx, gy = gradient
    h, w = gx.shape
    offsets = np.arange(-search, search + 1)
    points = curve[:, None] + offsets[None, :, None] * normal[:, None]
    x, y = points[..., 0].astype(np.float32), points[..., 1].astype(np.float32)
    inside = (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1)
    gxs = cv2.remap(gx, x, y, cv2.INTER_LINEAR)
    gys = cv2.remap(gy, x, y, cv2.INTER_LINEAR)
    strength = np.abs(gxs * normal[:, None, 0] + gys * normal[:, None, 1]) * inside
    score = strength * _window(search)
    score[:, [0, -1]] = 0  # a maximum on the window end is not a measured edge
    best = score.argmax(1)
    rows = np.arange(len(curve))
    found = visible & inside[:, search] & (strength[rows, best] >= config.min_gradient) & (best > 0)
    best = np.clip(best, 1, len(offsets) - 2)
    left, mid, right = strength[rows, best - 1], strength[rows, best], strength[rows, best + 1]
    curvature = left - 2 * mid + right
    shift = np.where(np.abs(curvature) > 1e-6, .5 * (left - right) / np.where(curvature == 0, 1, curvature), 0)
    distance = offsets[best] + np.clip(shift, -.5, .5)
    return found, distance, inside[:, search] & visible


def image_gradient(image, config=FitConfig()):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), config.blur_sigma)
    return cv2.Sobel(gray, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(gray, cv2.CV_32F, 0, 1) / 8


def arc_span(hit):
    """Fraction of the circle spanned by supported angles: 1 minus the largest unsupported gap."""
    if not hit.any():
        return 0.
    angles = np.nonzero(hit)[0]
    gaps = np.diff(np.append(angles, angles[0] + len(hit)))
    return float(1 - (gaps.max() - 1) / len(hit))


def _refine(gradient, vector, camera, model, config):
    vector = np.array(vector, float)
    last = None
    for search in config.search_px:
        for _ in range(3):
            data = _measure_rims(gradient, vector, camera, model, search, config)
            found, distance, _, base, normal = data
            if found.sum() < config.min_visible:
                return None
            jac = _rim_jacobian(vector, base, normal, camera, model)
            j, r = jac[found], distance[found]
            scale = max(config.huber_px, 1.5 * np.median(np.abs(r)) if search > 12 else 0)
            weight = 1 / np.maximum(1, np.abs(r) / scale)
            hessian = j.T @ (j * weight[:, None])
            hessian += 1e-6 * np.diag(np.diag(hessian) + 1e-9)
            try:
                delta = np.linalg.solve(hessian, j.T @ (r * weight))
            except np.linalg.LinAlgError:
                return None
            limits = np.array([.06, .06, .1, .2, .2])
            delta *= min(1., float((limits / np.maximum(np.abs(delta), 1e-12)).min()))
            vector = vector + delta
            if not (config.min_range < vector[2] < config.max_range and abs(vector[3]) < 1.4 and abs(vector[4]) < 1.2):
                return None
            last = data
    # Re-measure at the final pose so the residual describes what is returned.
    found, distance, expected, base, normal = _measure_rims(gradient, vector, camera, model, config.search_px[-1], config)
    inlier = found & (np.abs(distance) <= config.inlier_px)
    if inlier.sum() < config.min_visible or last is None:
        return None
    # Missing and far samples cost as much as the inlier limit, so a pose cannot win by explaining less.
    cost = float(np.where(inlier, np.abs(distance), config.inlier_px)[expected].mean())
    rms = float(np.sqrt((distance[inlier] ** 2).mean()))
    j = _rim_jacobian(vector, base, normal, camera, model)[inlier]
    # Neighbouring samples share blur and bias: count one independent sample per four.
    covariance = np.linalg.pinv(j.T @ j) * max(rms, .5) ** 2 * 4
    rim = [slice(0, 64), slice(64, 128)]
    framed = [max(int(expected[r].sum()), 1) for r in rim]
    return dict(vector=vector, cost=cost, rms=rms, near=float(inlier[:64].sum() / 64), far=float(inlier[64:].sum() / 64),
                near_framed=float(inlier[rim[0]].sum() / framed[0]), far_framed=float(inlier[rim[1]].sum() / framed[1]),
                near_span=arc_span(inlier[rim[0]]), far_span=arc_span(inlier[rim[1]]),
                support=float(inlier.sum() / max(expected.sum(), 1)), sigma=np.sqrt(np.maximum(np.diag(covariance), 0)))


def starts_around(pose):
    """Nearby starts for acquisition; a single start can settle on background edges."""
    c = np.array(pose.center)
    moves = [(0, 0, 1.), (12, 0, 1.), (-12, 0, 1.), (0, 8, 1.), (0, -8, 1.), (0, 0, 1.08), (0, 0, .92)]
    poses = [HoopPose(tuple(c * s), pose.yaw + y, pose.elevation + e) for y, e, s in moves]
    return poses + [pose.mirrored(), HoopPose(pose.center, -pose.yaw, pose.elevation)]


def band_evidence(image, gradient, vector, camera, model):
    """Does the area between the rims look like plain paper? Colour is never required to be white."""
    # Work in the rims' bounding box (with a margin wider than the erosion) rather than the whole frame:
    # integer polygons rasterise the same after a shift, and every per-pixel step is local, so the band and
    # the three numbers are exactly those of the whole-frame version.
    curves, ratios = [], []
    for points in rims(vector, model):
        curve = camera.project(points)
        curves.append(np.round(curve).astype(np.int32))
        axes = cv2.fitEllipse(curve.astype(np.float32))[1]
        ratios.append(min(axes) / max(max(axes), 1e-6))
    h, w = image.shape[:2]
    corners = np.concatenate(curves)
    x0, y0 = (min(max(int(v) - 8, 0), size) for v, size in zip(corners.min(0), (w, h)))
    x1, y1 = (int(v) + 9 for v in corners.max(0))
    x1, y1 = min(max(x1, x0), w), min(max(y1, y0), h)
    masks = []
    for curve in curves:
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        if mask.size:
            cv2.fillPoly(mask, [curve - np.array([x0, y0], np.int32)], 1)
        masks.append(mask)
    band = cv2.erode(masks[0] ^ masks[1], np.ones((9, 9), np.uint8)).astype(bool) if masks[0].size else masks[0] > 0
    area = band.sum() / (h * w)
    if not band.any():
        return min(ratios), 0., 0., 0.
    if image.ndim == 2:
        neutral = 1.
    else:
        hsv = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[band]
        neutral = float(((hsv[:, 1] <= 75) & (hsv[:, 2] >= 70) & (hsv[:, 2] <= 248)).mean())
    gx, gy = (g[y0:y1, x0:x1][band] for g in gradient)
    return min(ratios), neutral, float((np.hypot(gx, gy) < 2).mean()), float(area)


def fit_hoop(image, start, camera, model=HoopModel(), config=FitConfig(), acquire=True):
    """Refine start against image edges. Returns HoopFit or None if nothing fits.

    acquire tries several starts; use acquire=False only to follow a recent fit.
    """
    if tuple(camera.size) != (image.shape[1], image.shape[0]):
        raise ValueError(f'Camera is for {camera.size}, image is {(image.shape[1], image.shape[0])}')
    gradient = image_gradient(image, config)
    candidates = [c for c in (_refine(gradient, s.vector(), camera, model, config)
                              for s in (starts_around(start) if acquire else (start, start.mirrored()))) if c is not None]
    if not candidates:
        return None
    candidates.sort(key=lambda c: c['cost'])
    best, pose = candidates[0], HoopPose.from_vector(candidates[0]['vector'])
    alternative = None
    for other in candidates[1:]:
        second = HoopPose.from_vector(other['vector'])
        if axis_error_deg(pose, second) > 4 and other['cost'] <= best['cost'] * config.ambiguity_ratio:
            alternative = second
    reasons = []
    if best['rms'] > config.max_rms_px:
        reasons.append('residual')
    if best['near_framed'] < config.min_near_framed or best['near_span'] < config.min_near_span:
        reasons.append('near_arc')
    if best['far_framed'] < config.min_far_framed or best['far_span'] < config.min_far_span:
        reasons.append('far_arc')
    if best['support'] < config.min_support:
        reasons.append('unsupported')
    ratio, neutral, smooth, area = band_evidence(image, gradient, best['vector'], camera, model)
    if ratio < config.min_rim_ratio:
        reasons.append('edge_on')
    if neutral < config.min_band_neutral or smooth < config.min_band_smooth:
        reasons.append('not_paper')
    if area < config.min_band_area:
        reasons.append('band_too_small')
    accepted = not reasons
    axis_sigma = math.degrees(float(max(best['sigma'][3:])))
    axis_valid = accepted and alternative is None and axis_sigma <= config.max_axis_sigma_deg and \
        best['support'] >= config.min_axis_support and best['near_span'] >= config.min_axis_near_span and \
        best['far_span'] >= config.min_axis_far_span and np.linalg.norm(pose.center) >= config.min_axis_range
    if accepted and alternative is not None:
        reasons.append('ambiguous_axis')
    elif accepted and not axis_valid:
        reasons.append('axis_uncertain')
    if not accepted:
        phase = 'SEARCH'
    elif np.linalg.norm(pose.center) < config.near_range:
        phase = 'NEAR'
    else:
        phase = 'FAR' if best['near'] >= .5 and best['far'] >= .25 else 'CLIPPED'
    return HoopFit(pose, accepted, axis_valid, phase, best['rms'], best['near'], best['far'], neutral, smooth, best['support'],
                   axis_sigma, tuple(float(v) for v in best['sigma'][:3]), camera.calibration_id is not None,
                   alternative, reasons)


SEARCH_GRID = [(x, y, z, yaw) for z in (.4, .55, .8) for x in (-.4, -.15, .15, .4) for y in (-.2, 0., .2)
               for yaw in (-60, -25, 0, 25, 60)]


def search_hoop(image, camera, model=HoopModel(), config=FitConfig(), keep=4):
    """Slow search without a starting pose, for offline use until regions are learned."""
    coarse = FitConfig(search_px=(60, 30, 14), blur_sigma=3., min_support=config.min_support)
    gradient = image_gradient(image, coarse)
    found = []
    for x, y, z, yaw in SEARCH_GRID:
        result = _refine(gradient, HoopPose((x * z, y * z, z), yaw, 0.).vector(), camera, model, coarse)
        if result is not None and result['near_framed'] >= config.min_near_framed and result['far_framed'] >= config.min_far_framed:
            found.append(result)
    found.sort(key=lambda r: -r['support'])
    fits = []
    for result in found[:keep]:
        fit = fit_hoop(image, HoopPose.from_vector(result['vector']), camera, model, config)
        if fit is not None and fit.accepted:
            fits.append(fit)
    if not fits:
        return None
    best = max(fits, key=lambda f: f.visible_support)
    for other in fits:
        distinct = (axis_error_deg(best.pose, other.pose) > 4 or
                    np.linalg.norm(np.subtract(best.pose.center, other.pose.center)) > .05)
        if distinct:  # two places explain the image: neither is trusted
            best.axis_valid, best.alternative = False, other.pose
            best.reasons = ['ambiguous_hoop']
    return best
