#!/usr/bin/env python3
"""Ray-traced hoop images with exact pose, and a convergence benchmark for the solver."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raspberry_pi.underwater_vision.hoop import (Camera, HoopModel, HoopPose, axis_error_deg,  # noqa: E402
                                                 fit_hoop)


def background(rng, size, cluttered=True):
    """Pale wall with a blue panel, dark drawers and a floor line, like the tank."""
    w, h = size
    image = np.full((h, w, 3), (195, 205, 198), np.float32)
    image += cv2.resize(rng.normal(0, 8, (6, 8, 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    if cluttered:
        x = int(rng.uniform(.6, 1.) * w)
        cv2.rectangle(image, (x, 0), (w, h), (130, 50, 5), -1)
        x = int(rng.uniform(0, .4) * w)
        cv2.rectangle(image, (x, int(.35 * h)), (x + int(.15 * w), int(.75 * h)), (45, 55, 45), -1)
        for _ in range(4):
            y = int(rng.uniform(.38, .72) * h)
            cv2.line(image, (x, y), (x + int(.15 * w), y), (190, 190, 190), 4)
        cv2.line(image, (0, int(rng.uniform(.75, .9) * h)), (w, int(rng.uniform(.75, .9) * h)), (60, 70, 60), 10)
    return image


def render(pose, camera, model=HoopModel(), rng=None, blur=2., noise=2., cluttered=True, inside=(150, 160, 145),
           outside=(165, 165, 160), hoop=True, shading=.12):
    rng = np.random.default_rng(0) if rng is None else rng
    w, h = camera.size
    image = background(rng, camera.size, cluttered)
    if hoop:
        xs, ys = np.meshgrid(np.arange(w), np.arange(h))
        d = np.stack(((xs - camera.cx) / camera.fx, (ys - camera.cy) / camera.fy, np.ones_like(xs, float)), -1)
        n, c = pose.axis, np.array(pose.center)
        dn = np.einsum('ijk,k->ij', d, n)
        dp = d - dn[..., None] * n
        cp = c - (c @ n) * n
        a, b, e = np.maximum((dp ** 2).sum(-1), 1e-12), np.einsum('ijk,k->ij', dp, cp), cp @ cp - model.radius ** 2
        root = np.sqrt(np.maximum(b * b - a * e, 0))
        done = np.zeros((h, w), bool)
        for t, color, sign in (((b - root) / a, outside, -1), ((b + root) / a, inside, 1)):
            axial = t * dn - c @ n
            hit = (b * b > a * e) & (t > .02) & (np.abs(axial) <= model.depth / 2) & ~done
            shade = 1 + shading * ((t[..., None] * d)[..., 1] - c[1]) / model.radius
            image[hit] = (np.array(color, np.float32) * shade[..., None])[hit]
            done |= hit
    image = cv2.GaussianBlur(image, (0, 0), blur)
    return np.clip(image + rng.normal(0, noise, image.shape), 0, 255).astype(np.uint8)


def random_pose(rng, near=.4, far=1.1):
    z = rng.uniform(near, far)
    return HoopPose((rng.uniform(-.2, .2) * z, rng.uniform(-.15, .15) * z, z), rng.uniform(-45, 45), rng.uniform(-12, 12))


def perturb(rng, pose, scale=1.):
    c = np.array(pose.center) * [1, 1, 1 + scale * rng.uniform(-.06, .06)] + scale * rng.uniform(-.01, .01, 3)
    return HoopPose(tuple(c), pose.yaw + scale * rng.uniform(-8, 8), pose.elevation + scale * rng.uniform(-5, 5))


def benchmark(trials=60, blur=2., noise=2., cluttered=True, hoop=True, seed=0, scale=1., contrast=1., size=(1280, 960)):
    rng = np.random.default_rng(seed)
    camera = Camera(980, 980, size[0] / 2, size[1] / 2, size, calibration_id='synthetic')
    axis, lateral, distance, accepted, valid, wrong_accept, wrong_valid, ms = [], [], [], 0, 0, 0, 0, []
    for _ in range(trials):
        pose = random_pose(rng)
        wall = np.array([195, 205, 198.])
        colors = [tuple(wall + contrast * (np.array(v) - wall)) for v in ((150, 160, 145), (165, 165, 160))]
        image = render(pose, camera, rng=rng, blur=blur, noise=noise, cluttered=cluttered, hoop=hoop, inside=colors[0], outside=colors[1])
        started = time.perf_counter()
        fit = fit_hoop(image, perturb(rng, pose, scale), camera)
        ms.append((time.perf_counter() - started) * 1e3)
        if fit is None or not fit.accepted:
            continue
        accepted += 1
        error = np.array(fit.pose.center) - pose.center
        a, l = axis_error_deg(fit.pose, pose), float(np.hypot(*error[:2]))
        bad = a > 5 or l > .015 or not hoop
        wrong_accept += bad
        if fit.axis_valid:
            valid += 1
            wrong_valid += bad
            axis.append(a)
            lateral.append(l * 1e3)
            distance.append(abs(error[2]) / pose.center[2] * 100)
    q = lambda v: [round(float(x), 2) for x in np.percentile(v, (50, 95))] if v else None
    return dict(trials=trials, accepted=accepted, axis_valid=valid, accepted_but_wrong=wrong_accept, axis_valid_but_wrong=wrong_valid,
                axis_deg_p50_p95=q(axis), lateral_mm_p50_p95=q(lateral), range_pct_p50_p95=q(distance), ms_median=round(float(np.median(ms)), 1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=60)
    args = parser.parse_args(argv)
    cases = dict(plain_sharp=dict(blur=1.5, cluttered=False), cluttered_sharp=dict(blur=1.5), cluttered_blur_13px_edge=dict(blur=5),
                 cluttered_low_contrast=dict(contrast=.4), cluttered_bad_start=dict(scale=2.), no_hoop=dict(hoop=False))
    for name, options in cases.items():
        print(name, json.dumps(benchmark(args.trials, **options)), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
