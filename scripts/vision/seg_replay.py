#!/usr/bin/env python3
"""Draw a segmentation model's output on a video, with hoop pose from its masks."""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from raspberry_pi.underwater_vision.hoop import Camera, HoopModel, rims  # noqa: E402
from raspberry_pi.underwater_vision.hoop_tracker import HoopTracker  # noqa: E402
from scripts.vision.evaluate_seg import predictions  # noqa: E402
from scripts.vision.hoop_init import start_pose  # noqa: E402
from scripts.vision.label_tool import trial_split  # noqa: E402

COLORS = dict(testudo=(0, 140, 255), hoop_inside=(60, 220, 60), hoop_outside=(220, 60, 220), hoop_opening=(255, 200, 0))
RIM = dict(confirmed=(0, 255, 0), candidate=(0, 220, 255))


def count_frames(path):
    """Decoded frame count. The container header can disagree (2366 vs 2306 for underwater_test1)."""
    capture, count = cv2.VideoCapture(str(path)), 0
    while capture.grab():
        count += 1
    capture.release()
    return count


def largest_hoop(found, shape):
    regions = {c: [m for n, m, _ in found if n == c] for c in ('hoop_inside', 'hoop_outside', 'hoop_opening')}
    if not regions['hoop_inside'] or not regions['hoop_opening']:
        return None
    inside = max(regions['hoop_inside'], key=lambda m: m.sum())
    grown = cv2.dilate(inside.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    near = lambda c: max((m for m in regions[c] if (m & grown).any()), key=lambda m: m.sum(), default=np.zeros(shape, bool))
    return inside, near('hoop_outside'), near('hoop_opening')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('video', type=Path)
    parser.add_argument('output', type=Path, help='new .mp4 path')
    parser.add_argument('--conf', type=float, default=.4)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--trial-blocks', action='store_true', help='label each frame with its trial train/val block')
    parser.add_argument('--focal', type=float, default=980, help='pixels at 1280 wide; uncalibrated')
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    from ultralytics import YOLO
    model = YOLO(str(args.model))
    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 10.
    total = count_frames(args.video)
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    focal = args.focal * size[0] / 1280
    camera = Camera(focal, focal, size[0] / 2, size[1] / 2, size)
    tracker = HoopTracker(camera, HoopModel())
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    counts, index, millis = {}, 0, []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        started = time.perf_counter()
        result = model.predict(image, conf=args.conf, imgsz=640, device=args.device, verbose=False, retina_masks=True)[0]
        found = predictions(result, image.shape[:2])
        millis.append((time.perf_counter() - started) * 1e3)
        start = None
        if tracker.pose is None:
            regions = largest_hoop(found, image.shape[:2])
            start = start_pose(*regions, camera) if regions else None
        state = tracker.update(image, index / fps, start[0] if start else None)
        counts[state.state] = counts.get(state.state, 0) + 1
        view = image.copy()
        for name, mask, conf in found:
            view[mask] = (.55 * view[mask] + .45 * np.array(COLORS[name])).astype(np.uint8)
        for name, mask, conf in found:
            ys, xs = np.nonzero(mask)
            if name == 'testudo' and len(xs):
                cv2.putText(view, f'statue {conf:.2f}', (int(xs.min()), max(int(ys.min()) - 8, 20)), 0, .8, COLORS[name], 2)
        if state.fit is not None:
            for points in rims(state.fit.pose.vector(), HoopModel()):
                cv2.polylines(view, [np.round(camera.project(points)).astype(np.int32)], True, RIM[state.state], 3)
        hoop = (f'hoop {state.state}: yaw {state.fit.pose.yaw:+.0f} deg, elev {state.fit.pose.elevation:+.0f} deg, {state.phase}'
                if state.fit is not None else f'hoop {state.state}')
        lines = [f'{index / fps:6.1f}s  frame {index}', hoop]
        if args.trial_blocks:
            block = trial_split(index, total - 1)
            lines.append({'val': 'VALIDATION BLOCK (not trained on)', 'train': 'training block (seen in training)'}.get(block, 'gap'))
        cv2.rectangle(view, (0, size[1] - 34 * len(lines) - 12), (620, size[1]), (0, 0, 0), -1)
        for k, line in enumerate(lines):
            cv2.putText(view, line, (10, size[1] - 34 * (len(lines) - k) + 14), 0, .8, (255, 255, 255), 2)
        y = 30
        for name, color in COLORS.items():
            cv2.putText(view, name.replace('_', ' '), (size[0] - 210, y), 0, .7, color, 2)
            y += 28
        writer.write(view)
        index += 1
    writer.release()
    print(json.dumps(dict(frames=index, hoop_states=counts, model_ms_median=round(float(np.median(millis)), 1))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
