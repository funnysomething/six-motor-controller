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
    """Signed normal distance from each point to a closed curve."""
    delta = points[:, None] - curve[None]
    k = (delta ** 2).sum(2).argmin(1)
    tangent = (np.roll(curve, -1, 0) - np.roll(curve, 1, 0))[k]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-9)[:, None]
    d = points - curve[k]
    return d[:, 1] * tangent[:, 0] - d[:, 0] * tangent[:, 1]


def fit_clicks(near, far, camera, model=HoopModel()):
    """Least-squares cylinder through clicked rim points: (pose, depth, rms_px)."""
    near, far = (np.asarray(p, float).reshape(-1, 2) for p in (near, far))
    if len(near) < MIN_NEAR or len(far) < MIN_FAR or not (np.isfinite(near).all() and np.isfinite(far).all()):
        raise ValueError(f'Click at least {MIN_NEAR} near-rim and {MIN_FAR} far-rim points')

    def residual(v):
        curves = [camera.project(p) for p in rims(v[:5], HoopModel(model.radius, v[5]))]
        return np.concatenate((curve_distance(near, curves[0]), curve_distance(far, curves[1]),
                               [(v[5] - model.depth) / DEPTH_SIGMA]))

    center, size = near.mean(0), np.ptp(near, axis=0).max()
    best = None
    for zoom in (1., .7):
        z = float(np.clip(2 * model.radius * camera.fx / max(size, 20) * zoom, .15, 2.5))
        for yaw in (-65, -35, -10, 10, 35, 65):
            for elevation in (-20, 0, 20):
                pose = HoopPose(((center[0] - camera.cx) * z / camera.fx, (center[1] - camera.cy) * z / camera.fy, z), yaw, elevation)
                v = np.append(pose.vector(), model.depth)
                damping, r = 1e-2, residual(v)
                for _ in range(25):
                    jac = np.column_stack([(residual(v + h) - r) / 1e-5 for h in np.eye(6) * 1e-5])
                    hess = jac.T @ jac
                    step = np.linalg.solve(hess + damping * np.diag(np.diag(hess) + 1e-9), -jac.T @ r)
                    new = v + step
                    if not (.1 < new[2] < 3 and abs(new[3]) < 1.45 and abs(new[4]) < 1.3 and .03 < new[5] < .25):
                        damping *= 4
                        if damping > 1e6:
                            break
                        continue
                    r2 = residual(new)
                    if r2 @ r2 < r @ r:
                        done = r @ r - r2 @ r2 < 1e-6
                        v, r, damping = new, r2, max(damping / 4, 1e-8)
                        if done:
                            break
                    else:
                        damping *= 4
                        if damping > 1e6:
                            break
                if best is None or r @ r < best[1] @ best[1]:
                    best = v, r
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
