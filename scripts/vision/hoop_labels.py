"""Turn a few rim clicks into hoop region masks, and masks into YOLO polygons."""

import math
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raspberry_pi.underwater_vision.hoop import Camera, HoopModel, HoopPose, fit_hoop, rims  # noqa: E402

CLASSES = ('testudo', 'hoop_inside', 'hoop_outside', 'hoop_opening')
MIN_NEAR, MIN_FAR = 5, 3
DEPTH_SIGMA = .012  # label fits may bend the depth slightly; pose solving never does


def curve_distance(points, curve):
    """Signed normal distance from each point to a closed curve.

    Called thousands of times per hoop start, so it avoids np.roll and 2-element reductions; the arithmetic is
    the same operations in the same order, so results are bit-identical to the plain NumPy version.
    """
    n = len(curve)
    dx = points[:, 0, None] - curve[None, :, 0]
    dy = points[:, 1, None] - curve[None, :, 1]
    k = (dx * dx + dy * dy).argmin(1)
    tangent = curve[(k + 1) % n] - curve[(k - 1) % n]
    tx, ty = tangent[:, 0], tangent[:, 1]
    tangent /= np.maximum(np.sqrt(tx * tx + ty * ty), 1e-9)[:, None]
    d = points - curve[k]
    return d[:, 1] * tangent[:, 0] - d[:, 0] * tangent[:, 1]


def _batched_residuals(vectors, near, far, camera, model):
    """fit_clicks' residual for several 6-vectors at once (pinhole camera only).

    Mirrors rims, Camera.project and curve_distance operation by operation: the trigonometry stays on Python
    floats (math.sin can differ from np.sin in the last bit) and every array step is the same elementwise
    operation in the same order, so each row equals residual(vector) exactly.
    """
    k = len(vectors)
    axes, sides, ups, centers = (np.empty((k, 3)) for _ in range(4))
    depths = np.empty(k)
    for i, vec in enumerate(vectors):
        a, b = math.radians(math.degrees(float(vec[3]))), math.radians(math.degrees(float(vec[4])))
        n0, n1, n2 = math.sin(a) * math.cos(b), -math.sin(b), math.cos(a) * math.cos(b)
        u0, u1, u2 = 1. * n2 - 0. * n1, 0. * n0 - 0. * n2, 0. * n1 - 1. * n0
        norm = max(math.sqrt(u0 * u0 + u1 * u1 + u2 * u2), 1e-9)  # equals np.linalg.norm here, bit for bit
        u0, u1, u2 = u0 / norm, u1 / norm, u2 / norm
        axes[i], sides[i] = (n0, n1, n2), (u0, u1, u2)
        ups[i] = (n1 * u2 - n2 * u1, n2 * u0 - n0 * u2, n0 * u1 - n1 * u0)
        centers[i], depths[i] = vec[:3], vec[5]
    angles = np.linspace(0, 2 * math.pi, 64, endpoint=False)
    cos, sin = np.cos(angles)[None, :, None], np.sin(angles)[None, :, None]
    ring = model.radius * (cos * sides[:, None, :] + sin * ups[:, None, :])
    out = []
    for s, points2d in ((-1, near), (1, far)):
        pts = centers[:, None, :] + ((s * depths / 2)[:, None] * axes)[:, None, :] + ring
        z = np.maximum(pts[..., 2], 1e-3)
        cx = camera.fx * pts[..., 0] / z + camera.cx
        cy = camera.fy * pts[..., 1] / z + camera.cy
        dx = points2d[None, :, 0, None] - cx[:, None, :]
        dy = points2d[None, :, 1, None] - cy[:, None, :]
        nearest = (dx * dx + dy * dy).argmin(2)
        rows = np.arange(k)[:, None]
        tx = cx[rows, (nearest + 1) % 64] - cx[rows, (nearest - 1) % 64]
        ty = cy[rows, (nearest + 1) % 64] - cy[rows, (nearest - 1) % 64]
        length = np.maximum(np.sqrt(tx * tx + ty * ty), 1e-9)
        tx, ty = tx / length, ty / length
        ddx = points2d[None, :, 0] - cx[rows, nearest]
        ddy = points2d[None, :, 1] - cy[rows, nearest]
        out.append(ddy * tx - ddx * ty)
    extra = ((depths - model.depth) / DEPTH_SIGMA)[:, None]
    return list(np.concatenate((out[0], out[1], extra), axis=1))


def fit_clicks(near, far, camera, model=HoopModel()):
    """Least-squares cylinder through clicked rim points: (pose, depth, rms_px)."""
    near, far = (np.asarray(p, float).reshape(-1, 2) for p in (near, far))
    if len(near) < MIN_NEAR or len(far) < MIN_FAR or not (np.isfinite(near).all() and np.isfinite(far).all()):
        raise ValueError(f'Click at least {MIN_NEAR} near-rim and {MIN_FAR} far-rim points')

    def residual(v):
        curves = [camera.project(p) for p in rims(v[:5], HoopModel(model.radius, v[5]))]
        return np.concatenate((curve_distance(near, curves[0]), curve_distance(far, curves[1]),
                               [(v[5] - model.depth) / DEPTH_SIGMA]))

    def evaluate(vectors):
        if not vectors:
            return []
        if camera.dist:
            return [residual(v) for v in vectors]
        return _batched_residuals(vectors, near, far, camera, model)

    # Levenberg-Marquardt from 36 starts. The starts never interact until the best is chosen, so they advance
    # in lockstep and share one batched residual evaluation per step. Each start follows exactly the path it
    # would alone (same damping, same accept/reject, same 25-step limit), and the best is taken in the original
    # order with the original strict comparison, so the result is bit-identical to running them one by one.
    center, size = near.mean(0), np.ptp(near, axis=0).max()
    runs = []
    for zoom in (1., .7):
        z = float(np.clip(2 * model.radius * camera.fx / max(size, 20) * zoom, .15, 2.5))
        for yaw in (-65, -35, -10, 10, 35, 65):
            for elevation in (-20, 0, 20):
                pose = HoopPose(((center[0] - camera.cx) * z / camera.fx, (center[1] - camera.cy) * z / camera.fy, z), yaw, elevation)
                runs.append(dict(v=np.append(pose.vector(), model.depth), damping=1e-2, active=True))
    for run, r in zip(runs, evaluate([run['v'] for run in runs])):
        run['r'] = r
    perturb = np.eye(6) * 1e-5
    for _ in range(25):
        live = [run for run in runs if run['active']]
        if not live:
            break
        rows = evaluate([run['v'] + h for run in live for h in perturb])
        trials = []
        for i, run in enumerate(live):
            jac = np.column_stack([(row - run['r']) / 1e-5 for row in rows[6 * i:6 * i + 6]])
            hess = jac.T @ jac
            step = np.linalg.solve(hess + run['damping'] * np.diag(np.diag(hess) + 1e-9), -jac.T @ run['r'])
            new = run['v'] + step
            if not (.1 < new[2] < 3 and abs(new[3]) < 1.45 and abs(new[4]) < 1.3 and .03 < new[5] < .25):
                run['damping'] *= 4
                run['active'] = run['damping'] <= 1e6
                continue
            trials.append((run, new))
        for (run, new), r2 in zip(trials, evaluate([new for _, new in trials])):
            r = run['r']
            if r2 @ r2 < r @ r:
                done = r @ r - r2 @ r2 < 1e-6
                run['v'], run['r'], run['damping'] = new, r2, max(run['damping'] / 4, 1e-8)
                run['active'] = not done
            else:
                run['damping'] *= 4
                run['active'] = run['damping'] <= 1e6
    best = None
    for run in runs:
        if best is None or run['r'] @ run['r'] < best[1] @ best[1]:
            best = run['v'], run['r']
    v, r = best
    return HoopPose.from_vector(v[:5]), float(v[5]), float(np.sqrt((r[:-1] ** 2).mean()))


def snap(image, pose, depth, camera):
    """Refine clicks against image edges; None unless the solver accepts it close by."""
    fit = fit_hoop(image, pose, camera, HoopModel(depth=depth), acquire=False)
    if fit is None or not fit.accepted:
        return None
    moved = np.linalg.norm(np.subtract(fit.pose.center, pose.center)) / pose.center[2]
    return fit.pose if moved < .06 and math.degrees(math.acos(np.clip(fit.pose.axis @ pose.axis, -1, 1))) < 8 else None


def fill(polygon, shape):
    mask = np.zeros(shape, np.uint8)
    if len(polygon) >= 3:
        cv2.fillPoly(mask, [np.round(np.asarray(polygon, float)).astype(np.int32)], 1)
    return mask.astype(bool)


def hoop_masks(pose, depth, camera, erase=()):
    """Region masks keyed by class name. erase: polygons of things in front of the hoop."""
    shape = camera.size[1], camera.size[0]
    near_curve, far_curve = (camera.project(p) for p in rims(pose.vector(), HoopModel(depth=depth)))
    near, far = fill(near_curve, shape), fill(far_curve, shape)
    hull = fill(cv2.convexHull(np.vstack((near_curve, far_curve)).astype(np.float32))[:, 0], shape)
    masks = dict(hoop_inside=near & ~far, hoop_outside=hull & ~near, hoop_opening=near & far)
    for polygon in erase:
        hidden = fill(polygon, shape)
        masks = {k: m & ~hidden for k, m in masks.items()}
    return masks


def mask_polygon(mask, min_area=40):
    """One polygon for a mask with holes or several parts, joined by thin cuts."""
    found, tree = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_L1)
    if not found:
        return None
    parts = [c[:, 0] for c, h in zip(found, tree[0]) if len(c) >= 3 and cv2.contourArea(c) >= min_area]
    if not parts:
        return None
    parts.sort(key=lambda p: -cv2.contourArea(p))
    joined = parts[0]
    for part in parts[1:]:
        d = ((joined[:, None].astype(int) - part[None]) ** 2).sum(2)
        a, b = np.unravel_index(d.argmin(), d.shape)
        loop = np.vstack((part[b:], part[:b + 1]))
        joined = np.vstack((joined[:a + 1], loop, joined[a:]))
    return joined


def frame_objects(label, size):
    """[(class, polygon, is_reflection)] for a saved label."""
    camera = Camera(label['focal'], label['focal'], size[0] / 2, size[1] / 2, tuple(size))
    objects = []
    hidden = np.zeros((size[1], size[0]), bool)
    for area in label.get('ignore', []):
        hidden |= fill(area, hidden.shape)
    for statue in label['statues']:
        polygon = mask_polygon(fill(statue['polygon'], hidden.shape) & ~hidden)
        if polygon is not None:
            objects.append(('testudo', polygon, bool(statue['reflection'])))
    for hoop in label['hoops']:
        pose = HoopPose(tuple(hoop['center']), hoop['yaw'], hoop['elevation'])
        for name, mask in hoop_masks(pose, hoop['depth'], camera, label.get('erase', [])).items():
            polygon = mask_polygon(mask & ~hidden, 200)
            if polygon is not None:
                objects.append((name, polygon, bool(hoop['reflection'])))
    for region in label.get('regions', []):  # outlined by hand where no cylinder fits
        polygon = mask_polygon(fill(region['polygon'], hidden.shape) & ~hidden, 200)
        if polygon is not None:
            objects.append((region['name'], polygon, bool(region['reflection'])))
    return objects


IGNORE_GREY = 114  # the same grey Ultralytics uses to pad images


def paint_ignored(image, label):
    """Grey out areas that must count neither as hoop nor as background."""
    image = image.copy()
    for area in label.get('ignore', []):
        image[fill(area, image.shape[:2])] = IGNORE_GREY
    return image


def yolo_lines(objects, size):
    lines = []
    for name, polygon, _ in objects:
        points = np.clip(polygon / np.array(size, float), 0, 1)
        lines.append(' '.join([str(CLASSES.index(name))] + [f'{v:.5f}' for v in points.ravel()]))
    return lines
