#!/usr/bin/env python3
"""Score a segmentation model on an exported split, against the colour and YOLO26n baselines."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raspberry_pi.underwater_vision import detect_statues  # noqa: E402
from raspberry_pi.underwater_vision.hoop import Camera, HoopModel, HoopPose, axis_error_deg, fit_hoop  # noqa: E402
from scripts.vision.hoop_init import start_pose  # noqa: E402
from scripts.vision.hoop_labels import CLASSES, fill  # noqa: E402


def mask_iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def box(mask):
    ys, xs = np.nonzero(mask)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else (0, 0, 0, 0)


def box_iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return float(inter / max(area(a) + area(b) - inter, 1e-9))


def match(truth, found, score, threshold=.5):
    """Greedy one-to-one: (hits, misses, false)."""
    pairs = sorted(((score(t, f), i, j) for i, t in enumerate(truth) for j, f in enumerate(found)), reverse=True)
    used_t, used_f = set(), set()
    for value, i, j in pairs:
        if value >= threshold and i not in used_t and j not in used_f:
            used_t.add(i)
            used_f.add(j)
    return len(used_t), len(truth) - len(used_t), len(found) - len(used_f)


def read_labels(path, shape):
    objects = []
    for line in path.read_text().splitlines():
        values = line.split()
        polygon = np.array(values[1:], float).reshape(-1, 2) * (shape[1], shape[0])
        objects.append((CLASSES[int(values[0])], fill(polygon, shape)))
    return objects


def predictions(result, shape):
    if result.masks is None:
        return []
    out = []
    for c, conf, polygon in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.masks.xy):
        if len(polygon) >= 3:
            out.append((CLASSES[int(c)], fill(polygon, shape), conf))
    return out


def rates(total):
    hit, miss, false = (int(v) for v in total)
    return dict(found=hit, missed=miss, false=false, recall=round(hit / max(hit + miss, 1), 3),
                precision=round(hit / max(hit + false, 1), 3))


def hoop_truth(label, size):
    camera = Camera(label['focal'], label['focal'], size[0] / 2, size[1] / 2, size)
    return camera, [HoopPose(tuple(h['center']), h['yaw'], h['elevation']) for h in label['hoops'] if not h['reflection']]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--split', default='val')
    parser.add_argument('--labels', type=Path, help='session labels folder, for hoop pose comparison')
    parser.add_argument('--baseline', type=Path, help='old one-class detector .pt')
    parser.add_argument('--conf', type=float, default=.4)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True, help='new directory')
    args = parser.parse_args(argv)
    from ultralytics import YOLO
    args.output.mkdir(parents=True, exist_ok=False)
    model, old = YOLO(str(args.model)), YOLO(str(args.baseline)) if args.baseline else None
    totals = {c: np.zeros(3, int) for c in CLASSES}
    ious = {c: [] for c in CLASSES}
    colour, baseline = np.zeros(3, int), np.zeros(3, int)
    empty = dict(frames=0, model_frames_with_hoop=0, model_frames_with_statue=0, colour_frames=0, baseline_frames=0)
    pose = dict(labelled_real_hoops=0, regions_found=0, started=0, solver_accepted=0, axis_valid=0, axis_error_deg=[], axis_errors_over_10=0,
                frames_without_hoop=0, accepted_without_hoop=0, axis_valid_without_hoop=0)
    for path in sorted((args.dataset / 'images' / args.split).glob('*.jpg')):
        image = cv2.imread(str(path))
        shape, size = image.shape[:2], (image.shape[1], image.shape[0])
        truth = read_labels(args.dataset / 'labels' / args.split / (path.stem + '.txt'), shape)
        found = predictions(model.predict(image, conf=args.conf, imgsz=640, device=args.device, verbose=False, retina_masks=True)[0], shape)
        for c in CLASSES:
            t, f = [m for n, m in truth if n == c], [m for n, m, _ in found if n == c]
            totals[c] += match(t, f, mask_iou)
            ious[c] += [max((mask_iou(a, b) for b in f), default=0.) for a in t]
        statues = [box(m) for n, m in truth if n == 'testudo']
        blobs = [b.box for b in detect_statues(image)]
        colour += match(statues, blobs, box_iou)
        old_boxes = [tuple(b) for b in old.predict(image, conf=.25, imgsz=640, device=args.device, verbose=False)[0].boxes.xyxy.tolist()] if old else []
        baseline += match(statues, old_boxes, box_iou)
        names = {n for n, _, _ in found}
        hoop_free = not any(n.startswith('hoop') for n, _ in truth)
        if not truth:
            empty['frames'] += 1
            empty['model_frames_with_hoop'] += any(n.startswith('hoop') for n in names)
            empty['model_frames_with_statue'] += 'testudo' in names
            empty['colour_frames'] += bool(blobs)
            empty['baseline_frames'] += bool(old_boxes)
        start = fit = None
        regions = {c: [(m, v) for n, m, v in found if n == c] for c in CLASSES[1:]}
        if regions['hoop_inside'] and regions['hoop_opening']:
            blank = np.zeros(shape, bool)
            # One hoop per frame: largest inside region, with the opening and outside touching it.
            inside = max(regions['hoop_inside'], key=lambda r: r[0].sum())[0]
            grown = cv2.dilate(inside.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            touch = lambda c: max((m for m, _ in regions[c] if (m & grown).any()), key=lambda m: m.sum(), default=blank)
            camera = Camera(980 * size[0] / 1280, 980 * size[0] / 1280, size[0] / 2, size[1] / 2, size)
            start = start_pose(inside, touch('hoop_outside'), touch('hoop_opening'), camera)
            fit = fit_hoop(image, start[0], camera) if start else None
        if args.labels:
            label = json.loads((args.labels / (path.stem + '.json')).read_text())
            camera, truths = hoop_truth(label, size)
            if truths:
                pose['labelled_real_hoops'] += 1
                pose['regions_found'] += bool(regions['hoop_inside'] and regions['hoop_opening'])
                pose['started'] += start is not None
                if fit is not None and fit.accepted:
                    error = min(axis_error_deg(fit.pose, t) for t in truths)
                    pose['solver_accepted'] += 1
                    pose['axis_valid'] += bool(fit.axis_valid)
                    pose['axis_error_deg'].append(round(error, 1))
                    pose['axis_errors_over_10'] += error > 10
            elif hoop_free and not label['hoops'] and not label.get('ignore'):
                pose['frames_without_hoop'] += 1
                pose['accepted_without_hoop'] += bool(fit and fit.accepted)
                pose['axis_valid_without_hoop'] += bool(fit and fit.axis_valid)
        view = image.copy()
        colors = dict(testudo=(0, 160, 255), hoop_inside=(0, 255, 0), hoop_outside=(255, 0, 255), hoop_opening=(255, 200, 0))
        for n, m, _ in found:
            view[m] = (.5 * view[m] + .5 * np.array(colors[n])).astype(np.uint8)
        for n, m in truth:
            cv2.drawContours(view, cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 255, 255), 2)
        cv2.imwrite(str(args.output / path.name), view)
    summary = dict(model=str(args.model), split=args.split, conf=args.conf,
                   trial_only=json.loads((args.dataset / 'summary.json').read_text()).get('trial_only', False),
                   masks_at_iou_50={c: {**rates(totals[c]), 'median_iou': round(float(np.median(ious[c])), 3) if ious[c] else None} for c in CLASSES},
                   statue_boxes_at_iou_50=dict(colour=rates(colour), **(dict(old_detector=rates(baseline)) if old else {})),
                   empty_scenes=empty, hoop_pose=pose if args.labels else None,
                   note='Statue counts include reflections. Pose errors are against clicked labels at an assumed focal length, not measured truth.')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
